use crate::{
    console::{Console, Mode, Pose},
    motion::{reveal_wave, smootherstep, Roller, Spring, Spring2D},
    painting::{
        self, Colors, ConnState, Divider, Fonts, Layout, LogTone, PhaseTone, Scene, DEFAULT_RATIOS,
        SCENE,
    },
    Host, BACKENDS,
};
use serde::{Deserialize, Serialize};
use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    fs, io,
    path::PathBuf,
    ptr::{null, null_mut},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};
use windows::{
    core::PCWSTR,
    Win32::{Foundation::HWND as ComHwnd, System::Com::*, UI::Accessibility::*},
};
use windows_sys::{
    core::w,
    Win32::{
        Foundation::*,
        Graphics::{
            Dwm::{DwmFlush, DwmSetWindowAttribute},
            Gdi::*,
        },
        Storage::Xps::PrintWindow,
        System::{LibraryLoader::GetModuleHandleW, Registry::*},
        UI::{
            Controls::{
                SetWindowTheme, BST_CHECKED, DRAWITEMSTRUCT, MEASUREITEMSTRUCT, ODT_COMBOBOX,
                ODT_LISTBOX, ODT_STATIC, WM_MOUSELEAVE,
            },
            HiDpi::*,
            Input::KeyboardAndMouse::{
                EnableWindow, GetCapture, GetFocus, IsWindowEnabled, ReleaseCapture, SetCapture,
                SetFocus, TrackMouseEvent, TME_LEAVE, TRACKMOUSEEVENT, VK_ESCAPE, VK_SPACE,
            },
            WindowsAndMessaging::*,
        },
    },
};

#[repr(usize)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum Id {
    Theme = 101,
    Phase,
    PhaseNote,
    Notice,
    Score,
    Jumps,
    Hit,
    Land,
    Elapsed,
    ActualBackend,
    Kernel,
    Window,
    Countdown,
    Shortcuts,
    Backend,
    Daemon,
    Primary,
    Stop,
    Check,
    Empty,
    Ledger,
    LogSmaller,
    LogLarger,
    LogCopy,
}
use Id::*;
const IDS: &[(Id, &str)] = &[
    (Theme, "theme"),
    (Phase, "phase"),
    (PhaseNote, "phase-note"),
    (Notice, "notice"),
    (Score, "score"),
    (Jumps, "jumps"),
    (Hit, "hit"),
    (Land, "land"),
    (Elapsed, "elapsed"),
    (ActualBackend, "actual-backend"),
    (Kernel, "kernel"),
    (Window, "window"),
    (Countdown, "countdown"),
    (Shortcuts, "shortcuts"),
    (Backend, "backend"),
    (Daemon, "daemon"),
    (Primary, "primary"),
    (Stop, "stop"),
    (Check, "check"),
    (Empty, "empty"),
    (Ledger, "ledger"),
    (LogCopy, "log-copy"),
    (LogSmaller, "log-font-smaller"),
    (LogLarger, "log-font-larger"),
];
impl Id {
    pub fn from_raw(n: usize) -> Option<Self> {
        IDS.iter().find(|(id, _)| *id as usize == n).map(|x| x.0)
    }
}
pub fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(Some(0)).collect()
}
const ACTION: u32 = WM_APP + 1;
const RESIZE: u32 = WM_APP + 2;
const CLOSE: u32 = WM_APP + 3;
const SETTINGS: u32 = WM_APP + 4;
const SETTLE: u32 = WM_APP + 5;
const MOVED: u32 = WM_APP + 6;
const WAKE: u32 = WM_APP + 7;
const RESET_DIVIDER: u32 = WM_APP + 8;
const WORKER_WAKE: u32 = WM_APP + 9;

pub struct WorkerNotifier {
    hwnd: isize,
    pending: AtomicBool,
}

impl WorkerNotifier {
    fn new(hwnd: HWND) -> Arc<Self> {
        Arc::new(Self {
            hwnd: hwnd as isize,
            pending: AtomicBool::new(false),
        })
    }

    pub fn notify(&self) {
        if self.hwnd != 0 && !self.pending.swap(true, Ordering::AcqRel) {
            unsafe {
                PostMessageW(self.hwnd as HWND, WORKER_WAKE, 0, 0);
            }
        }
    }

    fn clear(&self) {
        self.pending.store(false, Ordering::Release);
    }
}

#[link(name = "user32")]
extern "system" {
    fn OpenClipboard(hwnd: HWND) -> i32;
    fn EmptyClipboard() -> i32;
    fn SetClipboardData(format: u32, mem: HANDLE) -> HANDLE;
    fn CloseClipboard() -> i32;
}

#[link(name = "winmm")]
extern "system" {
    fn timeBeginPeriod(period: u32) -> u32;
    fn timeEndPeriod(period: u32) -> u32;
}

/// Raises the system timer resolution only while animations run, so the
/// message-pumping frame wait can hit high refresh rates without busy-waiting.
struct HiResTimer(bool);
impl HiResTimer {
    fn set(&mut self, on: bool) {
        if self.0 != on {
            unsafe {
                if on {
                    timeBeginPeriod(1);
                } else {
                    timeEndPeriod(1);
                }
            }
            self.0 = on;
        }
    }
}
impl Drop for HiResTimer {
    fn drop(&mut self) {
        self.set(false);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FramePacing {
    vblank: Duration,
    active_target: Duration,
    pulse_target: Duration,
    active_vblanks: u32,
    pulse_vblanks: u32,
}

impl FramePacing {
    fn from_hz(hz: u32) -> Self {
        let hz = hz.clamp(50, 480);
        let vblank = Duration::from_secs_f64(1.0 / hz as f64);
        // 50..=144 Hz: exact 1:1 native VSync (60/120/144 Hz, zero beat judder).
        // 145..=260 Hz (e.g. 165/240 Hz): exact 2:1 VBlank divisor (e.g. 120.00 Hz @ 240 Hz).
        // >260 Hz: exact integer divisor targeting ~120 Hz.
        let active_vblanks = if hz <= 144 {
            1
        } else if hz <= 260 {
            2
        } else {
            (hz / 120).max(2)
        };
        // Pulse targets ~60 Hz on an exact integer VBlank divisor (e.g. 4 on 240 Hz, 2 on 120/144 Hz).
        let pulse_vblanks = ((hz as f32 / 60.0).round() as u32).max(1);
        Self {
            vblank,
            active_target: vblank * active_vblanks,
            pulse_target: vblank * pulse_vblanks,
            active_vblanks,
            pulse_vblanks,
        }
    }
}

unsafe fn monitor_refresh_hz(hwnd: HWND) -> u32 {
    let mon = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
    if !mon.is_null() {
        let mut info = MONITORINFOEXW {
            monitorInfo: MONITORINFO {
                cbSize: std::mem::size_of::<MONITORINFOEXW>() as u32,
                ..Default::default()
            },
            szDevice: [0u16; 32],
        };
        if GetMonitorInfoW(mon, (&mut info.monitorInfo as *mut MONITORINFO).cast()) != 0 {
            let mut dm = DEVMODEW {
                dmSize: std::mem::size_of::<DEVMODEW>() as u16,
                ..Default::default()
            };
            if EnumDisplaySettingsW(info.szDevice.as_ptr(), ENUM_CURRENT_SETTINGS, &mut dm) != 0
                && dm.dmDisplayFrequency > 1
            {
                return dm.dmDisplayFrequency.clamp(50, 480);
            }
        }
    }
    let dc = GetDC(hwnd);
    let hz = if dc.is_null() {
        60
    } else {
        let hz = GetDeviceCaps(dc, VREFRESH as _);
        ReleaseDC(hwnd, dc);
        if hz > 1 { hz as u32 } else { 60 }
    };
    hz.clamp(50, 480)
}

#[link(name = "kernel32")]
extern "system" {
    fn GlobalAlloc(flags: u32, bytes: usize) -> HANDLE;
    fn GlobalLock(mem: HANDLE) -> *mut std::ffi::c_void;
    fn GlobalUnlock(mem: HANDLE) -> i32;
    fn GlobalFree(mem: HANDLE) -> HANDLE;
    fn QueryPerformanceCounter(lp: *mut i64) -> i32;
    fn QueryPerformanceFrequency(lp: *mut i64) -> i32;
}

/// High-resolution monotonic frame clock backed by `QueryPerformanceCounter`.
/// Resets cleanly when waking from `Idle` so the first animation frame never jumps.
struct QpcClock {
    inv_freq: f64,
    last: i64,
    was_idle: bool,
}

impl QpcClock {
    fn new() -> Self {
        let (inv_freq, now) = unsafe {
            let mut freq = 0i64;
            let mut cnt = 0i64;
            QueryPerformanceFrequency(&mut freq);
            QueryPerformanceCounter(&mut cnt);
            let inv = if freq > 0 { 1.0 / freq as f64 } else { 0.0 };
            (inv, cnt)
        };
        Self {
            inv_freq,
            last: now,
            was_idle: true,
        }
    }

    fn now_ticks() -> i64 {
        let mut cnt = 0i64;
        unsafe {
            QueryPerformanceCounter(&mut cnt);
        }
        cnt
    }

    fn mark_idle(&mut self) {
        self.was_idle = true;
    }

    fn reset_to(&mut self, ticks: i64) {
        self.last = ticks;
        self.was_idle = false;
    }

    fn tick(&mut self, fallback_frame_s: f32) -> f32 {
        let cur = Self::now_ticks();
        if self.inv_freq <= 0.0 {
            self.last = cur;
            self.was_idle = false;
            return fallback_frame_s.clamp(1e-4, 1.0 / 30.0);
        }
        if self.was_idle {
            self.last = cur;
            self.was_idle = false;
            return 1e-4;
        }
        let delta = cur.saturating_sub(self.last).max(0);
        self.last = cur;
        let dt = (delta as f64 * self.inv_freq) as f32;
        if !dt.is_finite() {
            1e-4
        } else {
            dt.clamp(1e-4, 1.0 / 30.0)
        }
    }

    fn elapsed_since(&self, start_ticks: i64) -> f32 {
        if self.inv_freq <= 0.0 {
            return 0.0;
        }
        let delta = Self::now_ticks().saturating_sub(start_ticks).max(0);
        let s = (delta as f64 * self.inv_freq) as f32;
        if s.is_finite() {
            s.max(0.0)
        } else {
            0.0
        }
    }
}

unsafe fn copy_to_clipboard(hwnd: HWND, text: &str) -> bool {
    if text.is_empty() || OpenClipboard(hwnd) == 0 {
        return false;
    }
    let mut ok = false;
    if EmptyClipboard() != 0 {
        let utf16: Vec<u16> = text.encode_utf16().chain(Some(0)).collect();
        let bytes = utf16.len() * 2;
        let mem = GlobalAlloc(0x0002 /* GMEM_MOVEABLE */, bytes);
        if !mem.is_null() {
            let ptr = GlobalLock(mem) as *mut u16;
            if !ptr.is_null() {
                std::ptr::copy_nonoverlapping(utf16.as_ptr(), ptr, utf16.len());
                GlobalUnlock(mem);
                if !SetClipboardData(13 /* CF_UNICODETEXT */, mem).is_null() {
                    ok = true;
                } else {
                    GlobalFree(mem);
                }
            } else {
                GlobalFree(mem);
            }
        }
    }
    CloseClipboard();
    ok
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
struct UiPrefs {
    dark: Option<bool>,
    manual_theme: bool,
    ratios: [f32; 3],
    log_size: i32,
    width: i32,
    height: i32,
}

impl Default for UiPrefs {
    fn default() -> Self {
        Self {
            dark: None,
            manual_theme: false,
            ratios: DEFAULT_RATIOS,
            log_size: 12,
            width: 1200,
            height: 830,
        }
    }
}

impl UiPrefs {
    fn sanitized(mut self) -> Self {
        for r in &mut self.ratios {
            if !r.is_finite() {
                *r = 0.62;
            }
            *r = r.clamp(0.15, 0.85);
        }
        self.log_size = self.log_size.clamp(10, 20);
        self.width = self.width.clamp(700, 3840);
        self.height = self.height.clamp(550, 2160);
        self
    }
    fn path() -> Option<PathBuf> {
        if std::env::var_os("JUMPBOT_NO_INPUT").is_some() {
            return None;
        }
        std::env::current_exe()
            .ok()
            .map(|p| p.with_file_name("ui-state.json"))
    }
    fn load() -> Self {
        let Some(path) = Self::path() else {
            return Self::default();
        };
        fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_json::from_str::<Self>(&s).ok())
            .map(Self::sanitized)
            .unwrap_or_default()
    }
    fn save(&self) {
        let Some(path) = Self::path() else {
            return;
        };
        if let Ok(json) = serde_json::to_vec_pretty(&self.clone().sanitized()) {
            let _ = fs::write(path, json);
        }
    }
}

struct FadeSurface {
    overlay: HWND,
    dc: HDC,
    bmp: HBITMAP,
    old: HGDIOBJ,
    bits: *mut u32,
    w: i32,
    h: i32,
    src_pixels: Vec<u32>,
}

static WAKE_PENDING: AtomicBool = AtomicBool::new(false);

thread_local! {
    static FADE_SURFACE: RefCell<Option<FadeSurface>> = const { RefCell::new(None) };
    static CONTROL_PROCS: RefCell<HashMap<isize, WNDPROC>> = RefCell::new(HashMap::new());
    static HOVERED_CONTROLS: RefCell<HashMap<isize, bool>> = RefCell::new(HashMap::new());
    static DIRTY_CURSOR_MASK: Cell<u32> = const { Cell::new(0) };
}

fn id_bit(id: Id) -> u32 {
    let idx = (id as usize).saturating_sub(Theme as usize);
    if idx < 32 { 1u32 << idx } else { 0 }
}

unsafe fn post_coalesced_wake(parent: HWND) {
    if !parent.is_null() && !WAKE_PENDING.swap(true, Ordering::AcqRel) {
        PostMessageW(parent, WAKE, 0, 0);
    }
}

unsafe fn dismiss_fade_surface() {
    let surf = FADE_SURFACE.with_borrow_mut(Option::take);
    if let Some(surf) = surf {
        if !surf.overlay.is_null() {
            SetWindowPos(
                surf.overlay,
                null_mut(),
                0,
                0,
                0,
                0,
                SWP_HIDEWINDOW | SWP_NOACTIVATE | SWP_NOZORDER | SWP_NOMOVE | SWP_NOSIZE,
            );
        }
        SelectObject(surf.dc, surf.old);
        DeleteObject(surf.bmp);
        DeleteDC(surf.dc);
    }
}

/// Renders only the dirty expanding annulus `[r_min, r_max]` into `dst` (top-down 32-bit
/// premultiplied BGRA) with a quintic feathered edge and warm luminous amber wavefront ring.
/// Uses integer `dist_sq` bounds + slice `.fill(0)` / `copy_from_slice` fast paths so only the
/// narrow feathered wavefront band runs `sqrt`/`smootherstep`.
#[allow(clippy::too_many_arguments)]
fn render_reveal_band(
    dst: &mut [u32],
    src: &[u32],
    w: i32,
    h: i32,
    cx: i32,
    cy: i32,
    prev_r: f32,
    r: f32,
    feather_half: f32,
    ring_half: f32,
    rim_glow: f32,
) {
    if w <= 0 || h <= 0 {
        return;
    }
    let count = (w as usize).saturating_mul(h as usize);
    if dst.len() < count || src.len() < count {
        return;
    }
    let band_pad = feather_half.max(ring_half) + 2.0;
    let r_min = (prev_r.min(r) - band_pad).max(0.0);
    let r_max = (prev_r.max(r) + band_pad).max(0.0);
    if r_max <= 0.0 {
        return;
    }
    let r_max_i = r_max.ceil() as i32;
    let y0 = (cy - r_max_i).max(0);
    let y1 = (cy + r_max_i + 1).min(h);
    let r_min_sq = r_min * r_min;
    let r_max_sq = r_max * r_max;
    let inner_edge = r - feather_half;
    let outer_edge = r + feather_half;
    let clear_r = inner_edge.min(r - ring_half).max(0.0);
    let keep_r = outer_edge.max(r + ring_half).max(0.0);
    let clear_sq = clear_r * clear_r;
    let keep_sq = keep_r * keep_r;
    let clear_sq_i = clear_sq.floor() as i64;
    let keep_sq_i = keep_sq.ceil() as i64;
    let inv_ring = 1.0 / ring_half.max(1.0);
    let has_rim = rim_glow > 1e-4;

    for y in y0..y1 {
        let dy_i = (y - cy) as i64;
        let dy2_i = dy_i * dy_i;
        let dy2 = dy2_i as f32;
        if dy2 > r_max_sq {
            continue;
        }
        let dx_outer = (r_max_sq - dy2).sqrt().ceil() as i32;
        let lx0 = (cx - dx_outer).max(0);
        let rx1 = (cx + dx_outer + 1).min(w);
        let row_off = (y as usize) * (w as usize);

        let spans: [(i32, i32); 2] = if r_min > 0.0 && dy2 < r_min_sq {
            let dx_inner = (r_min_sq - dy2).sqrt().floor() as i32;
            let lx1 = (cx - dx_inner).clamp(lx0, rx1);
            let rx0 = (cx + dx_inner).clamp(lx0, rx1);
            [(lx0, lx1), (rx0, rx1)]
        } else {
            [(lx0, rx1), (0, 0)]
        };

        // Precompute fully-cleared inner [clear_l, clear_r_x) and fully-opaque outer thresholds.
        let clear_span = if clear_r > 0.0 && dy2 < clear_sq {
            let dx_c = (clear_sq - dy2).sqrt().floor() as i32;
            Some(((cx - dx_c).max(0), (cx + dx_c + 1).min(w)))
        } else {
            None
        };
        let keep_dx = if dy2 < keep_sq {
            Some((keep_sq - dy2).sqrt().ceil() as i32)
        } else {
            None
        };

        for (sx0, sx1) in spans {
            if sx0 >= sx1 {
                continue;
            }
            // Fast path: entire span lies strictly outside keep_r -> copy source directly.
            let Some(dx_k) = keep_dx else {
                let s = row_off + sx0 as usize;
                let e = row_off + sx1 as usize;
                dst[s..e].copy_from_slice(&src[s..e]);
                continue;
            };
            let keep_l = (cx - dx_k).clamp(sx0, sx1);
            let keep_r_x = (cx + dx_k + 1).clamp(sx0, sx1);
            if keep_l > sx0 {
                let s = row_off + sx0 as usize;
                let e = row_off + keep_l as usize;
                dst[s..e].copy_from_slice(&src[s..e]);
            }
            if sx1 > keep_r_x {
                let s = row_off + keep_r_x as usize;
                let e = row_off + sx1 as usize;
                dst[s..e].copy_from_slice(&src[s..e]);
            }
            let mid0 = keep_l;
            let mid1 = keep_r_x;
            if mid0 >= mid1 {
                continue;
            }
            // Fast path: carve out fully-cleared inner portion with SIMD slice .fill(0).
            let blend_spans: [(i32, i32); 2] = if let Some((cl0, cl1)) = clear_span {
                let c0 = cl0.clamp(mid0, mid1);
                let c1 = cl1.clamp(mid0, mid1);
                if c1 > c0 {
                    dst[row_off + c0 as usize..row_off + c1 as usize].fill(0);
                    [(mid0, c0), (c1, mid1)]
                } else {
                    [(mid0, mid1), (0, 0)]
                }
            } else {
                [(mid0, mid1), (0, 0)]
            };

            for (bx0, bx1) in blend_spans {
                for x in bx0..bx1 {
                    let dx_i = (x - cx) as i64;
                    let dist_sq_i = dx_i * dx_i + dy2_i;
                    let idx = row_off + x as usize;
                    if dist_sq_i <= clear_sq_i {
                        dst[idx] = 0;
                        continue;
                    }
                    if dist_sq_i >= keep_sq_i {
                        dst[idx] = src[idx];
                        continue;
                    }
                    let dist = (dist_sq_i as f32).sqrt();
                    let old_a = smootherstep(inner_edge, outer_edge, dist);
                    let d_ring = (dist - r).abs() * inv_ring;
                    let (ring_a, core_t) = if has_rim && d_ring < 1.0 {
                        let bell = 1.0 - smootherstep(0.0, 1.0, d_ring);
                        let core = bell * bell;
                        (
                            ((0.52 * bell + 0.32 * core) * rim_glow).clamp(0.0, 0.88),
                            (core * 0.65).clamp(0.0, 1.0),
                        )
                    } else {
                        (0.0, 0.0)
                    };
                    if old_a <= 0.002 && ring_a <= 0.002 {
                        dst[idx] = 0;
                        continue;
                    }
                    if old_a >= 0.998 && ring_a <= 0.002 {
                        dst[idx] = src[idx];
                        continue;
                    }
                    let spx = src[idx];
                    let ob = (spx & 0xff) as f32;
                    let og = ((spx >> 8) & 0xff) as f32;
                    let or = ((spx >> 16) & 0xff) as f32;

                    // Warm amber-to-ivory luminous wavefront ring composited OVER old snapshot.
                    let rr = 255.0;
                    let rg = 179.0 + (238.0 - 179.0) * core_t;
                    let rb = 31.0 + (192.0 - 31.0) * core_t;

                    let keep = old_a * (1.0 - ring_a);
                    let out_a = (ring_a + keep).clamp(0.0, 1.0);
                    let a_u8 = ((out_a * 255.0 + 0.5) as u32).min(255);
                    let r_pm = ((rr * ring_a + or * keep + 0.5) as u32).min(a_u8);
                    let g_pm = ((rg * ring_a + og * keep + 0.5) as u32).min(a_u8);
                    let b_pm = ((rb * ring_a + ob * keep + 0.5) as u32).min(a_u8);
                    dst[idx] = (a_u8 << 24) | (r_pm << 16) | (g_pm << 8) | b_pm;
                }
            }
        }
    }
}

unsafe extern "system" fn control_wndproc(h: HWND, msg: u32, wp: usize, lp: isize) -> isize {
    let key = h as isize;
    let orig = CONTROL_PROCS.with_borrow(|m| m.get(&key).copied().flatten());
    if msg == WM_ERASEBKGND {
        return 1;
    }
    let id = Id::from_raw(GetDlgCtrlID(h) as usize);
    if msg == WM_PAINT
        && matches!(
            id,
            Some(
                Phase
                    | PhaseNote
                    | ActualBackend
                    | Kernel
                    | Notice
                    | Daemon
                    | Backend
                    | Shortcuts
            )
        )
    {
        let mut ps = PAINTSTRUCT::default();
        let dc = BeginPaint(h, &mut ps);
        let ui_state = SendMessageW(h, 0x0129 /* WM_QUERYUISTATE */, 0, 0);
        let focused = GetFocus() == h && (ui_state & 0x1 /* UISF_HIDEFOCUS */ == 0);
        let disabled = IsWindowEnabled(h) == 0;
        match id {
            Some(Phase) => painting::phase_badge(h, dc),
            Some(PhaseNote) => painting::phase_note(h, dc),
            Some(ActualBackend) => painting::metric_chip(h, dc, ActualBackend),
            Some(Kernel) => painting::metric_chip(h, dc, Kernel),
            Some(Notice) => painting::notice_banner(h, dc),
            Some(Daemon) => painting::daemon_checkbox(h, dc, focused, disabled),
            Some(Backend) => painting::backend_combo(h, dc, focused, disabled),
            Some(Shortcuts) => painting::shortcuts_bar(h, dc),
            _ => {}
        }
        EndPaint(h, &ps);
        return 0;
    }
    let mut wake = false;
    if let Some(id) = id.filter(|id| {
        !matches!(
            id,
            Phase | PhaseNote | ActualBackend | Kernel | Notice | Shortcuts
        )
    }) {
        if msg == WM_SETCURSOR && IsWindowEnabled(h) != 0 {
            SetCursor(LoadCursorW(null_mut(), IDC_HAND));
            return 1;
        }
        match msg {
            WM_MOUSEMOVE => {
                let x = lp as i16 as i32;
                let mut cr = RECT::default();
                GetClientRect(h, &mut cr);
                let w = (cr.right - cr.left).max(1);
                let u = (x as f32 / w as f32).clamp(0.0, 1.0);
                let first = HOVERED_CONTROLS.with_borrow_mut(|m| {
                    let entry = m.entry(key).or_insert(false);
                    if !*entry {
                        *entry = true;
                        true
                    } else {
                        false
                    }
                });
                if first {
                    let mut tme = TRACKMOUSEEVENT {
                        cbSize: std::mem::size_of::<TRACKMOUSEEVENT>() as u32,
                        dwFlags: TME_LEAVE,
                        hwndTrack: h,
                        dwHoverTime: 0,
                    };
                    TrackMouseEvent(&mut tme);
                }
                let mut need_paint = first;
                SCENE.with_borrow_mut(|slot| {
                    if let Some(s) = slot {
                        let anim = s.buttons.entry(id).or_default();
                        if (anim.cursor_u - u).abs() > 0.015 {
                            anim.cursor_u = u;
                            need_paint = true;
                        }
                        if first {
                            if s.motion {
                                anim.hover.set_target(1.0);
                            } else {
                                anim.hover.snap(1.0);
                            }
                        }
                    }
                });
                // Coalesce high-polling-rate mouse specular sweeps into the VSync frame tick
                // instead of flooding InvalidateRect on every 500-1000 Hz WM_MOUSEMOVE.
                if need_paint {
                    DIRTY_CURSOR_MASK.set(DIRTY_CURSOR_MASK.get() | id_bit(id));
                    wake = true;
                }
            }
            WM_MOUSELEAVE => {
                HOVERED_CONTROLS.with_borrow_mut(|m| {
                    m.insert(key, false);
                });
                SCENE.with_borrow_mut(|slot| {
                    if let Some(s) = slot {
                        let anim = s.buttons.entry(id).or_default();
                        if s.motion {
                            anim.hover.set_target(0.0);
                            anim.press.set_target(0.0);
                        } else {
                            anim.hover.snap(0.0);
                            anim.press.snap(0.0);
                        }
                    }
                });
                InvalidateRect(h, null(), 0);
                wake = true;
            }
            WM_LBUTTONDOWN | WM_LBUTTONDBLCLK => {
                SCENE.with_borrow_mut(|slot| {
                    if let Some(s) = slot {
                        let anim = s.buttons.entry(id).or_default();
                        if s.motion {
                            anim.press.set_target(1.0);
                        } else {
                            anim.press.snap(1.0);
                        }
                    }
                });
                InvalidateRect(h, null(), 0);
                wake = true;
            }
            WM_LBUTTONUP | WM_CAPTURECHANGED | WM_KILLFOCUS => {
                SCENE.with_borrow_mut(|slot| {
                    if let Some(s) = slot {
                        let anim = s.buttons.entry(id).or_default();
                        if s.motion {
                            anim.press.set_target(0.0);
                        } else {
                            anim.press.snap(0.0);
                        }
                    }
                });
                InvalidateRect(h, null(), 0);
                wake = true;
            }
            WM_SETFOCUS => {
                InvalidateRect(h, null(), 0);
            }
            WM_KEYDOWN if wp == VK_SPACE as usize => {
                SCENE.with_borrow_mut(|slot| {
                    if let Some(s) = slot {
                        let anim = s.buttons.entry(id).or_default();
                        if s.motion {
                            anim.press.set_target(1.0);
                        } else {
                            anim.press.snap(1.0);
                        }
                    }
                });
                InvalidateRect(h, null(), 0);
                wake = true;
            }
            WM_KEYUP if wp == VK_SPACE as usize => {
                SCENE.with_borrow_mut(|slot| {
                    if let Some(s) = slot {
                        let anim = s.buttons.entry(id).or_default();
                        if s.motion {
                            anim.press.set_target(0.0);
                        } else {
                            anim.press.snap(0.0);
                        }
                    }
                });
                InvalidateRect(h, null(), 0);
                wake = true;
            }
            _ => {}
        }
    }
    let res = if let Some(orig) = orig {
        CallWindowProcW(Some(orig), h, msg, wp, lp)
    } else {
        DefWindowProcW(h, msg, wp, lp)
    };
    if id == Some(Daemon) && matches!(msg, BM_SETCHECK | WM_LBUTTONUP | WM_KEYUP) {
        let checked = SendMessageW(h, BM_GETCHECK, 0, 0) == BST_CHECKED as isize;
        let target = if checked { 1.0 } else { 0.0 };
        SCENE.with_borrow_mut(|slot| {
            if let Some(s) = slot {
                if s.motion {
                    s.daemon_check.set_target(target);
                } else {
                    s.daemon_check.snap(target);
                }
            }
        });
        InvalidateRect(h, null(), 0);
        wake = true;
    }
    if wake {
        post_coalesced_wake(GetParent(h));
    }
    res
}

unsafe extern "system" fn fade_wndproc(h: HWND, msg: u32, wp: usize, lp: isize) -> isize {
    match msg {
        WM_NCHITTEST => HTTRANSPARENT as isize,
        WM_ERASEBKGND => 1,
        WM_WINDOWPOSCHANGING if lp != 0 => {
            if FADE_SURFACE.with_borrow(Option::is_none) {
                let pos = &mut *(lp as *mut WINDOWPOS);
                pos.flags &= !SWP_SHOWWINDOW;
                pos.flags |= SWP_HIDEWINDOW;
                return 0;
            }
            DefWindowProcW(h, msg, wp, lp)
        }
        WM_SHOWWINDOW if wp != 0 => {
            if FADE_SURFACE.with_borrow(Option::is_none) {
                SetWindowPos(
                    h,
                    null_mut(),
                    0,
                    0,
                    0,
                    0,
                    SWP_HIDEWINDOW | SWP_NOACTIVATE | SWP_NOZORDER | SWP_NOMOVE | SWP_NOSIZE,
                );
                return 0;
            }
            DefWindowProcW(h, msg, wp, lp)
        }
        _ => DefWindowProcW(h, msg, wp, lp),
    }
}

fn is_roller(id: Id) -> bool {
    matches!(id, Score | Jumps | Hit | Land | Elapsed | Countdown)
}
unsafe fn divider_cursor(d: Divider) {
    let shape = if d == Divider::Columns {
        IDC_SIZEWE
    } else {
        IDC_SIZENS
    };
    SetCursor(LoadCursorW(null_mut(), shape));
}

unsafe fn end_drag(hwnd: HWND) {
    let settled = SCENE.with_borrow_mut(|s| {
        let s = s.as_mut()?;
        let (d, _) = s.drag.take()?;
        let need_font_snap = (s.font_scale - s.layout.scale).abs() > 1e-4;
        let was_fast = std::mem::replace(&mut s.fast_resize, need_font_snap);
        Some((
            s.layout.pixels(s.layout.band(d)),
            (was_fast && d != Divider::RightRow).then(|| s.layout.diagram_pixels()),
            was_fast,
            need_font_snap,
        ))
    });
    if let Some((rect, board, was_fast, need_font_snap)) = settled {
        InvalidateRect(hwnd, &rect, 0);
        if was_fast && !need_font_snap {
            KillTimer(hwnd, 2);
        }
        if let Some(board) = board {
            InvalidateRect(hwnd, &board, 0);
        }
        // ReleaseCapture synchronously sends WM_CAPTURECHANGED back into this procedure.
        if GetCapture() == hwnd {
            ReleaseCapture();
        }
        PostMessageW(hwnd, SETTLE, 0, 0);
    }
}

unsafe fn log_position(list: HWND) -> (isize, bool) {
    let top = SendMessageW(list, LB_GETTOPINDEX, 0, 0);
    let mut r = RECT::default();
    GetClientRect(list, &mut r);
    let page = (r.bottom as isize / SendMessageW(list, LB_GETITEMHEIGHT, 0, 0).max(1)).max(1);
    (top, top + page >= SendMessageW(list, LB_GETCOUNT, 0, 0))
}
unsafe fn restore_log_position(list: HWND, top: isize, tail: bool) {
    let n = SendMessageW(list, LB_GETCOUNT, 0, 0);
    if n > 0 {
        SendMessageW(
            list,
            LB_SETTOPINDEX,
            if tail { n - 1 } else { top } as usize,
            0,
        );
    }
}

unsafe fn place_controls(
    hwnd: HWND,
    layout: Layout,
    previous: Option<Layout>,
    fonts_changed: bool,
) {
    place_controls_region(hwnd, layout, previous, fonts_changed, None);
}

unsafe fn place_controls_region(
    hwnd: HWND,
    layout: Layout,
    previous: Option<Layout>,
    fonts_changed: bool,
    parent_dirty: Option<RECT>,
) {
    let mut moved: Vec<(Id, HWND, RECT)> = Vec::with_capacity(IDS.len());
    for &(id, _) in IDS {
        let child = GetDlgItem(hwnd, id as i32);
        if fonts_changed {
            let font = SCENE.with_borrow(|s| s.as_ref().unwrap().fonts.control(id));
            SendMessageW(child, WM_SETFONT, font as usize, 0);
            if id == Backend {
                let item_h = layout.px(28).max(20) as isize;
                SendMessageW(child, CB_SETITEMHEIGHT, usize::MAX, item_h);
                SendMessageW(child, CB_SETITEMHEIGHT, 0, item_h);
            }
        }
        let r = layout.bounds(id);
        if previous.is_none_or(|old| EqualRect(&old.bounds(id), &r) == 0) {
            moved.push((id, child, r));
        }
    }
    // Keep the same content in view when a divider or the notice changes its height.
    let ledger_pos = (!fonts_changed)
        .then(|| {
            moved
                .iter()
                .find(|(id, _, _)| *id == Ledger)
                .filter(|(_, child, _)| IsWindowVisible(*child) != 0)
                .map(|&(_, child, _)| (child, log_position(child)))
        })
        .flatten();
    if !moved.is_empty() {
        let mut batched = false;
        let mut hdwp = BeginDeferWindowPos(moved.len() as i32);
        if !hdwp.is_null() {
            let mut ok = true;
            for &(_, child, r) in &moved {
                hdwp = DeferWindowPos(
                    hdwp,
                    child,
                    null_mut(),
                    r.left,
                    r.top,
                    r.right - r.left,
                    r.bottom - r.top,
                    SWP_NOZORDER | SWP_NOACTIVATE | SWP_NOCOPYBITS | SWP_NOREDRAW,
                );
                if hdwp.is_null() {
                    ok = false;
                    break;
                }
            }
            if ok && EndDeferWindowPos(hdwp) != 0 {
                batched = true;
            }
        }
        if !batched {
            for &(_, child, r) in &moved {
                MoveWindow(child, r.left, r.top, r.right - r.left, r.bottom - r.top, 0);
            }
        }
    }
    if let Some((child, (top, tail))) = ledger_pos {
        restore_log_position(child, top, tail);
    }
    if previous.is_none() || fonts_changed {
        RedrawWindow(
            hwnd,
            null(),
            null_mut(),
            RDW_INVALIDATE | RDW_ERASE | RDW_FRAME | RDW_ALLCHILDREN,
        );
        return;
    }
    if moved.is_empty() {
        // Same geometry: nothing to repaint (avoids a second full frame after WM_SIZE).
        return;
    }
    // Children that kept their rectangle stay valid thanks to WS_CLIPCHILDREN, so only
    // the dirty parent region and the moved controls need a new frame.
    let dirty_ptr = parent_dirty
        .as_ref()
        .map_or(null(), |r| r as *const RECT);
    RedrawWindow(hwnd, dirty_ptr, null_mut(), RDW_INVALIDATE | RDW_NOCHILDREN);
    let fast_resize = SCENE.with_borrow(|s| s.as_ref().is_some_and(|sc| sc.fast_resize));
    for &(id, child, _) in &moved {
        if fast_resize {
            if IsWindowVisible(child) != 0 {
                InvalidateRect(child, null(), 0);
            }
        } else {
            let flags = if matches!(id, Backend | Ledger | Empty | Window) {
                RDW_INVALIDATE | RDW_ERASE | RDW_FRAME | RDW_ALLCHILDREN
            } else {
                RDW_INVALIDATE | RDW_NOCHILDREN
            };
            RedrawWindow(child, null(), null_mut(), flags);
        }
    }
}

unsafe fn set_divider_hover(hwnd: HWND, hovered: Option<Divider>) {
    let mut dirty = [None; 3];
    let mut changed = false;
    SCENE.with_borrow_mut(|slot| {
        let Some(s) = slot else { return };
        if s.hovered_divider == hovered {
            return;
        }
        let prev = s.hovered_divider;
        s.hovered_divider = hovered;
        changed = true;
        for (i, d) in [Divider::Columns, Divider::LeftRow, Divider::RightRow]
            .into_iter()
            .enumerate()
        {
            let target = if hovered == Some(d) { 1.0 } else { 0.0 };
            if s.motion {
                s.divider_hover[i].set_target(target);
            } else {
                s.divider_hover[i].snap(target);
            }
            if prev == Some(d) || hovered == Some(d) {
                let mut r = s.layout.pixels(s.layout.band(d));
                let pad = s.layout.px(2).max(2);
                r.left -= pad;
                r.top -= pad;
                r.right += pad;
                r.bottom += pad;
                dirty[i] = Some(r);
            }
        }
    });
    for rect in dirty.into_iter().flatten() {
        InvalidateRect(hwnd, &rect, 0);
    }
    if changed {
        PostMessageW(hwnd, WAKE, 0, 0);
    }
}

unsafe extern "system" fn wndproc(h: HWND, msg: u32, wp: usize, lp: isize) -> isize {
    match msg {
        WM_SETCURSOR if wp == h as usize && lp as u16 == HTCLIENT as u16 => {
            let mut pt = POINT::default();
            let in_client = GetCursorPos(&mut pt) != 0 && ScreenToClient(h, &mut pt) != 0;
            let d = SCENE.with_borrow(|s| {
                let s = s.as_ref()?;
                s.drag.map(|(d, _)| d).or_else(|| {
                    if in_client {
                        s.layout.hit(pt.x, pt.y)
                    } else {
                        None
                    }
                })
            });
            if let Some(d) = d {
                divider_cursor(d);
                1
            } else {
                DefWindowProcW(h, msg, wp, lp)
            }
        }
        WM_LBUTTONDBLCLK => {
            let x = lp as i16 as i32;
            let y = (lp >> 16) as i16 as i32;
            let hit = SCENE.with_borrow(|s| s.as_ref()?.layout.hit(x, y));
            if let Some(d) = hit {
                PostMessageW(h, RESET_DIVIDER, d as usize, 0);
                return 0;
            }
            DefWindowProcW(h, msg, wp, lp)
        }
        WM_LBUTTONDOWN | WM_MOUSEMOVE | WM_LBUTTONUP => {
            let x = lp as i16 as i32;
            let y = (lp >> 16) as i16 as i32;
            if msg == WM_LBUTTONDOWN {
                let hit = SCENE.with_borrow(|s| {
                    let l = s.as_ref()?.layout;
                    let d = l.hit(x, y)?;
                    Some((d, l.logical_axis(d, x, y) - l.position(d)))
                });
                if let Some((d, offset)) = hit {
                    SetCapture(h);
                    if GetCapture() == h {
                        let rect = SCENE.with_borrow_mut(|s| {
                            let s = s.as_mut().unwrap();
                            s.drag = Some((d, offset));
                            s.layout.pixels(s.layout.band(d))
                        });
                        InvalidateRect(h, &rect, 0);
                        divider_cursor(d);
                    }
                    return 0;
                }
            } else if GetCapture() == h {
                let changed = SCENE.with_borrow_mut(|s| {
                    let s = s.as_mut()?;
                    let (d, offset) = s.drag?;
                    let old = s.layout;
                    if s.layout.move_to(d, old.logical_axis(d, x, y) - offset, s.motion) {
                        if old.position(d) != s.layout.position(d) {
                            s.fast_resize = true;
                        }
                        Some((d, old, s.layout))
                    } else {
                        None
                    }
                });
                if let Some((d, old, layout)) = changed {
                    if old.position(d) != layout.position(d) {
                        let dirty = layout.divider_dirty_pixels(d);
                        place_controls_region(h, layout, Some(old), false, Some(dirty));
                    } else if old.stretch != layout.stretch {
                        InvalidateRect(h, &layout.pixels(layout.band(d)), 0);
                    }
                }
                if msg == WM_MOUSEMOVE
                    && SCENE.with_borrow(|s| s.as_ref().is_some_and(|sc| sc.fast_resize))
                {
                    SetTimer(h, 2, 140, None);
                }
                if msg == WM_LBUTTONUP {
                    end_drag(h);
                }
                return 0;
            } else if msg == WM_MOUSEMOVE {
                let hit = SCENE.with_borrow(|s| s.as_ref()?.layout.hit(x, y));
                if hit.is_some() {
                    let mut tme = TRACKMOUSEEVENT {
                        cbSize: std::mem::size_of::<TRACKMOUSEEVENT>() as u32,
                        dwFlags: TME_LEAVE,
                        hwndTrack: h,
                        dwHoverTime: 0,
                    };
                    TrackMouseEvent(&mut tme);
                }
                set_divider_hover(h, hit);
            }
            DefWindowProcW(h, msg, wp, lp)
        }
        WM_MOUSELEAVE => {
            set_divider_hover(h, None);
            0
        }
        WM_CANCELMODE => {
            end_drag(h);
            DefWindowProcW(h, msg, wp, lp)
        }
        WM_CAPTURECHANGED => {
            let band = SCENE.with_borrow_mut(|s| {
                let s = s.as_mut()?;
                let (d, _) = s.drag.take()?;
                Some(s.layout.pixels(s.layout.band(d)))
            });
            if let Some(rect) = band {
                InvalidateRect(h, &rect, 0);
                PostMessageW(h, SETTLE, 0, 0);
            }
            0
        }
        WM_PAINT => {
            painting::paint(h);
            0
        }
        WM_ERASEBKGND => 1,
        WM_MEASUREITEM if lp != 0 => {
            let m = &mut *(lp as *mut MEASUREITEMSTRUCT);
            if m.CtlID == Backend as u32 {
                m.itemHeight = SCENE.with_borrow(|s| {
                    s.as_ref().map_or(28, |sc| sc.layout.px(28).max(20))
                }) as u32;
                1
            } else if m.CtlID == Ledger as u32 {
                m.itemHeight = 22;
                1
            } else {
                0
            }
        }
        WM_DRAWITEM if lp != 0 => {
            let d = &*(lp as *const DRAWITEMSTRUCT);
            match d.CtlType {
                ODT_STATIC => painting::roller(d),
                ODT_COMBOBOX => painting::combo_item(d),
                ODT_LISTBOX => painting::ledger_item(d),
                _ => painting::button(d),
            }
            1
        }
        WM_CTLCOLORSTATIC | WM_CTLCOLORBTN | WM_CTLCOLORLISTBOX | WM_CTLCOLOREDIT => {
            let dc = wp as HDC;
            let ctrl = lp as HWND;
            let id = Id::from_raw(GetDlgCtrlID(ctrl) as usize);
            SCENE.with_borrow(|s| {
                if let Some(s) = s {
                    let bg = s.bg(id);
                    SetBkColor(dc, bg);
                    SetDCBrushColor(dc, bg);
                    let muted_placeholder = matches!(id, Some(Window | ActualBackend | Kernel)) && {
                        let mut buf = [0u16; 16];
                        let n = GetWindowTextW(ctrl, buf.as_mut_ptr(), buf.len() as i32);
                        let t = String::from_utf16_lossy(&buf[..n.max(0) as usize]);
                        t == "—" || t == "窗口未连接"
                    };
                    SetTextColor(
                        dc,
                        if matches!(id, Some(Phase | Notice)) {
                            0x151818
                        } else if id == Some(Empty) || muted_placeholder {
                            s.colors.muted
                        } else {
                            s.colors.ink
                        },
                    );
                    GetStockObject(DC_BRUSH) as isize
                } else {
                    DefWindowProcW(h, msg, wp, lp)
                }
            })
        }
        WM_COMMAND => {
            let id = wp & 0xffff;
            let code = wp >> 16;
            if code == BN_CLICKED as usize
                && lp != 0
                && GetDlgItem(h, id as i32) == lp as HWND
                && IsWindowEnabled(lp as HWND) != 0
            {
                PostMessageW(h, ACTION, id, lp);
            } else if id == Backend as usize && matches!(code, 7 | 8) && lp != 0 {
                // CBN_DROPDOWN (7) / CBN_CLOSEUP (8): smoothly flip chevron & active border.
                let target = if code == 7 { 1.0 } else { 0.0 };
                SCENE.with_borrow_mut(|slot| {
                    if let Some(s) = slot {
                        if s.motion {
                            s.combo_open.set_target(target);
                        } else {
                            s.combo_open.snap(target);
                        }
                    }
                });
                InvalidateRect(lp as HWND, null(), 0);
                PostMessageW(h, WAKE, 0, 0);
            }
            0
        }
        WM_SETTINGCHANGE | WM_THEMECHANGED => {
            PostMessageW(h, SETTINGS, 0, 0);
            0
        }
        WM_SYSCOMMAND if (wp & 0xfff0) == SC_MINIMIZE as usize => {
            dismiss_fade_surface();
            DefWindowProcW(h, msg, wp, lp)
        }
        WM_MOVE => {
            dismiss_fade_surface();
            PostMessageW(h, MOVED, 0, 0);
            DefWindowProcW(h, msg, wp, lp)
        }
        WM_SIZE => {
            end_drag(h);
            dismiss_fade_surface();
            if wp == SIZE_MINIMIZED as usize {
                KillTimer(h, 2);
                PostMessageW(h, WAKE, 0, 0);
            } else {
                let mut r = RECT::default();
                GetClientRect(h, &mut r);
                if r.right > 0 && r.bottom > 0 {
                    let dpi = GetDpiForWindow(h);
                    let mut live = None;
                    SCENE.with_borrow_mut(|slot| {
                        if let Some(s) = slot {
                            let old = s.layout;
                            let next = Layout::new(
                                r.right,
                                r.bottom,
                                dpi,
                                old.top,
                                old.ratios,
                                [0; 3],
                            );
                            // Showing a settled window also sends WM_SIZE. A pending resize
                            // still needs its timer restored after minimization.
                            if next == old && !s.fast_resize {
                                return;
                            }
                            s.layout = next;
                            s.fast_resize = true;
                            live = Some((old, next));
                        }
                    });
                    if let Some((old, next)) = live {
                        place_controls(h, next, Some(old), false);
                        SetTimer(h, 2, 140, None);
                    }
                }
            }
            0
        }
        WM_DPICHANGED if lp != 0 => {
            let r = *(lp as *const RECT);
            SetWindowPos(
                h,
                null_mut(),
                r.left,
                r.top,
                r.right - r.left,
                r.bottom - r.top,
                SWP_NOZORDER | SWP_NOACTIVATE,
            );
            PostMessageW(h, RESIZE, 0, 0);
            0
        }
        WM_GETMINMAXINFO if lp != 0 => {
            let m = &mut *(lp as *mut MINMAXINFO);
            let dpi = GetDpiForWindow(h).max(96) as i32;
            m.ptMinTrackSize = POINT {
                x: 700 * dpi / 96,
                y: 550 * dpi / 96,
            };
            0
        }
        WM_CLOSE => {
            PostMessageW(h, CLOSE, 0, 0);
            0
        }
        WM_DESTROY => {
            PostQuitMessage(0);
            0
        }
        _ => DefWindowProcW(h, msg, wp, lp),
    }
}
fn system_dark() -> bool {
    unsafe {
        let mut value = 1u32;
        let mut size = 4;
        RegGetValueW(
            HKEY_CURRENT_USER,
            w!("Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize"),
            w!("AppsUseLightTheme"),
            RRF_RT_REG_DWORD,
            null_mut(),
            (&mut value as *mut u32).cast(),
            &mut size,
        ) == 0
            && value == 0
    }
}
fn system_motion() -> bool {
    unsafe {
        let mut enabled = 0i32;
        SystemParametersInfoW(
            SPI_GETCLIENTAREAANIMATION,
            0,
            (&mut enabled as *mut i32).cast(),
            0,
        ) != 0
            && enabled != 0
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum AnimateMode {
    Idle,
    Pulse,
    Active,
}

const REVEAL_DURATION_S: f32 = 0.38;

struct Fade {
    overlay: HWND,
    start_ticks: i64,
    screen_pt: POINT,
    center: POINT,
    max_r: f32,
    feather_half: f32,
    ring_half: f32,
    w: i32,
    h: i32,
    prev_r: f32,
    last_r: f32,
}

impl Fade {
    unsafe fn step(&mut self, elapsed_s: f32, upload: bool) -> bool {
        if elapsed_s >= REVEAL_DURATION_S {
            return false;
        }
        let (radius_frac, rim_glow) = reveal_wave(elapsed_s, REVEAL_DURATION_S);
        let start_r = -self.feather_half - self.ring_half;
        let end_r = self.max_r + self.feather_half + self.ring_half + 4.0;
        let r = start_r + radius_frac * (end_r - start_r);
        if (r - self.last_r).abs() < 0.05 && rim_glow < 1e-4 {
            return true;
        }
        let updated = FADE_SURFACE.with_borrow_mut(|slot| {
            let Some(surf) = slot.as_mut() else {
                return false;
            };
            if surf.w != self.w || surf.h != self.h || surf.bits.is_null() {
                return false;
            }
            let count = (surf.w as usize).saturating_mul(surf.h as usize);
            let dst = std::slice::from_raw_parts_mut(surf.bits, count);
            render_reveal_band(
                dst,
                &surf.src_pixels,
                surf.w,
                surf.h,
                self.center.x,
                self.center.y,
                self.prev_r,
                r,
                self.feather_half,
                self.ring_half,
                rim_glow,
            );
            if upload {
                let size = SIZE {
                    cx: surf.w,
                    cy: surf.h,
                };
                let src_pt = POINT { x: 0, y: 0 };
                let blend = BLENDFUNCTION {
                    BlendOp: AC_SRC_OVER as u8,
                    BlendFlags: 0,
                    SourceConstantAlpha: 255,
                    AlphaFormat: AC_SRC_ALPHA as u8,
                };
                UpdateLayeredWindow(
                    self.overlay,
                    null_mut(),
                    &self.screen_pt,
                    &size,
                    surf.dc,
                    &src_pt,
                    0,
                    &blend,
                    ULW_ALPHA,
                );
            }
            true
        });
        if !updated {
            return false;
        }
        self.prev_r = r;
        self.last_r = r;
        true
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct StageFields {
    conn_state: ConnState,
    combo_streak: u32,
    footer_telemetry: String,
    conn_pulse_active: bool,
    stage_alert: bool,
}

fn derive_conn_state(s: &Console) -> ConnState {
    if s.mode == Mode::Live {
        if matches!(s.phase.as_str(), "starting" | "stopped" | "paused") {
            ConnState::Disconnected
        } else if matches!(
            s.phase.as_str(),
            "waiting_window" | "capture_blocked" | "resuming"
        ) {
            ConnState::Waiting
        } else if s.status["window"]["title"].is_string() {
            ConnState::Connected
        } else {
            ConnState::Waiting
        }
    } else {
        ConnState::Disconnected
    }
}

fn sync_scene_stage_fields(s: &Console, motion: bool) -> StageFields {
    let notice = !s.notice.is_empty();
    let conn_state = derive_conn_state(s);
    let tone = PhaseTone::for_phase(&s.phase, notice);
    StageFields {
        conn_state,
        combo_streak: s.combo_streak(),
        footer_telemetry: s.telemetry_summary().unwrap_or_default(),
        conn_pulse_active: motion
            && s.mode == Mode::Live
            && matches!(conn_state, ConnState::Connected | ConnState::Waiting),
        stage_alert: tone == PhaseTone::Alert,
    }
}

struct View {
    hwnd: HWND,
    fade_overlay: HWND,
    annotations: IAccPropServices,
    text: HashMap<Id, String>,
    log_sequence: u64,
    log_epoch: u64,
    log_size: i32,
    last_scale: f32,
    wide_scratch: Vec<u16>,
    dark: bool,
    manual: bool,
    motion: bool,
    font_resource: HANDLE,
    timer: u32,
    transition: Instant,
    top: Spring,
    divider_springs: [Option<Spring>; 3],
    ratio_springs: [Option<Spring>; 3],
    initial_ratios: [f32; 3],
    countdown_max: Option<f32>,
    copied_until: Option<Instant>,
    cursor_active_until: Option<Instant>,
    fade: Option<Fade>,
    clock: QpcClock,
    last_charge_paint: Instant,
    last_top_sheen_paint: Instant,
    last_beacon_paint: Instant,
    last_primary_paint: Instant,
    last_conn_paint: Instant,
    last_score_val: Option<i64>,
    last_jumps_val: Option<i64>,
    last_elapsed_sec: Option<Option<u64>>,
    last_caption_colors: Option<(u32, u32, u32)>,
}
impl View {
    unsafe fn new(hwnd: HWND, prefs: &UiPrefs) -> Result<Self, Box<dyn std::error::Error>> {
        let annotations = CoCreateInstance(&CAccPropServices, None, CLSCTX_INPROC_SERVER)?;
        let font = include_bytes!("../ui/Saira.ttf");
        let mut count = 0;
        let font_resource = AddFontMemResourceEx(
            font.as_ptr().cast(),
            font.len() as u32,
            null(),
            &raw mut count,
        );
        let now = Instant::now();
        let dark = if prefs.manual_theme {
            prefs.dark.unwrap_or_else(system_dark)
        } else {
            system_dark()
        };
        let v = Self {
            hwnd,
            fade_overlay: null_mut(),
            annotations,
            text: HashMap::new(),
            log_sequence: 0,
            log_epoch: 0,
            log_size: prefs.log_size,
            last_scale: 0.0,
            wide_scratch: Vec::new(),
            dark,
            manual: prefs.manual_theme,
            motion: system_motion(),
            font_resource,
            timer: 0,
            transition: now,
            top: Spring::smooth(144.0),
            divider_springs: [None; 3],
            ratio_springs: [None; 3],
            initial_ratios: prefs.ratios,
            countdown_max: None,
            copied_until: None,
            cursor_active_until: None,
            fade: None,
            clock: QpcClock::new(),
            last_charge_paint: now,
            last_top_sheen_paint: now,
            last_beacon_paint: now,
            last_primary_paint: now,
            last_conn_paint: now,
            last_score_val: None,
            last_jumps_val: None,
            last_elapsed_sec: None,
            last_caption_colors: None,
        };
        for &(id, name) in IDS {
            let (class, style, caption) = match id {
                LogCopy | LogSmaller | LogLarger | Theme | Primary | Stop | Check => (
                    w!("BUTTON"),
                    WS_TABSTOP | BS_OWNERDRAW as u32,
                    match id {
                        LogCopy => "复制",
                        LogSmaller => "A−",
                        LogLarger => "A+",
                        Stop => "停止",
                        Check => "无输入自检",
                        Primary => "启动脚本",
                        _ => "深色模式",
                    },
                ),
                Daemon => (
                    w!("BUTTON"),
                    WS_TABSTOP | BS_AUTOCHECKBOX as u32,
                    "窗口重新打开后继续",
                ),
                Backend => (
                    w!("COMBOBOX"),
                    WS_TABSTOP
                        | WS_VSCROLL
                        | CBS_DROPDOWNLIST as u32
                        | CBS_OWNERDRAWFIXED as u32
                        | CBS_HASSTRINGS as u32,
                    "",
                ),
                Ledger => (
                    w!("LISTBOX"),
                    WS_TABSTOP
                        | WS_VSCROLL
                        | LBS_NOINTEGRALHEIGHT as u32
                        | LBS_OWNERDRAWFIXED as u32
                        | LBS_HASSTRINGS as u32,
                    "",
                ),
                Empty => (
                    w!("STATIC"),
                    0x1 | 0x200, // SS_CENTER | SS_CENTERIMAGE: centered empty-state hint
                    "启动或自检后，这里会显示运行日志。",
                ),
                _ if is_roller(id) => (w!("STATIC"), 0x80 | 0x0D, ""),
                _ => (
                    w!("STATIC"),
                    0x200
                        | 0x4000
                        | 0x80
                        | if matches!(id, Shortcuts) {
                            2
                        } else if id == Phase {
                            1
                        } else {
                            0
                        },
                    "",
                ),
            };
            let child = CreateWindowExW(
                0,
                class,
                wide(caption).as_ptr(),
                WS_CHILD | WS_VISIBLE | style,
                0,
                0,
                1,
                1,
                hwnd,
                id as usize as HMENU,
                GetModuleHandleW(null()),
                null(),
            );
            if child.is_null() {
                return Err(io::Error::last_os_error().into());
            }
            if matches!(
                id,
                LogCopy
                    | LogSmaller
                    | LogLarger
                    | Theme
                    | Primary
                    | Stop
                    | Check
                    | Daemon
                    | Backend
                    | Phase
                    | PhaseNote
                    | ActualBackend
                    | Kernel
                    | Notice
                    | Shortcuts
            ) {
                let prev = SetWindowLongPtrW(
                    child,
                    GWLP_WNDPROC,
                    control_wndproc as *const () as isize,
                );
                if prev != 0 {
                    let proc: WNDPROC = std::mem::transmute::<isize, WNDPROC>(prev);
                    CONTROL_PROCS.with_borrow_mut(|m| {
                        m.insert(child as isize, proc);
                    });
                }
            }
            let annotate = |prop, s: &str| {
                let w = wide(s);
                v.annotations.SetHwndPropStr(
                    ComHwnd(child),
                    OBJID_CLIENT as u32,
                    0,
                    prop,
                    PCWSTR(w.as_ptr()),
                )
            };
            annotate(AutomationId_Property_GUID, name)?;
            match id {
                Backend => annotate(PROPID_ACC_NAME, "识别后端")?,
                Ledger => annotate(PROPID_ACC_NAME, "最近运行日志")?,
                LogCopy => annotate(PROPID_ACC_NAME, "复制运行日志")?,
                LogSmaller => annotate(PROPID_ACC_NAME, "减小日志字号")?,
                LogLarger => annotate(PROPID_ACC_NAME, "增大日志字号")?,
                _ => {}
            }
        }
        for (label, _) in BACKENDS {
            v.send(Backend, CB_ADDSTRING, 0, wide(label).as_ptr() as isize);
        }
        v.send(Backend, CB_SETCURSEL, 0, 0);
        v.send(Daemon, BM_SETCHECK, BST_CHECKED as usize, 0);
        v.enabled(LogSmaller, v.log_size > 10);
        v.enabled(LogLarger, v.log_size < 20);
        Ok(v)
    }
    unsafe fn save_prefs(&self) {
        let mut wp = WINDOWPLACEMENT {
            length: std::mem::size_of::<WINDOWPLACEMENT>() as u32,
            ..Default::default()
        };
        let r = if GetWindowPlacement(self.hwnd, &mut wp) != 0 {
            wp.rcNormalPosition
        } else {
            let mut r = RECT::default();
            if GetWindowRect(self.hwnd, &mut r) == 0 {
                return;
            }
            r
        };
        let dpi = GetDpiForWindow(self.hwnd).max(96) as i32;
        let width = (r.right - r.left) * 96 / dpi;
        let height = (r.bottom - r.top) * 96 / dpi;
        let ratios = SCENE
            .with_borrow(|s| s.as_ref().map(|sc| sc.layout.ratios))
            .unwrap_or(self.initial_ratios);
        UiPrefs {
            dark: Some(self.dark),
            manual_theme: self.manual,
            ratios,
            log_size: self.log_size,
            width,
            height,
        }
        .save();
    }
    unsafe fn child(&self, id: Id) -> HWND {
        GetDlgItem(self.hwnd, id as i32)
    }
    unsafe fn send(&self, id: Id, msg: u32, wp: usize, lp: isize) -> isize {
        SendMessageW(self.child(id), msg, wp, lp)
    }
    unsafe fn text(&mut self, id: Id, s: &str) {
        if self.text.get(&id).is_none_or(|old| old != s) {
            if is_roller(id) {
                let animate = self.motion && self.text.contains_key(&id);
                SCENE.with_borrow_mut(|scene| {
                    if let Some(scene) = scene {
                        scene.rollers.entry(id).or_default().set(s, animate);
                    }
                });
                SetWindowTextW(self.child(id), wide(s).as_ptr());
                self.text.insert(id, s.into());
                InvalidateRect(self.child(id), null(), 0);
                return;
            }
            if id == Phase && self.text.contains_key(&Phase) {
                SCENE.with_borrow_mut(|scene| {
                    if let Some(scene) = scene {
                        if self.motion {
                            scene.phase_slide.snap(0.0);
                            scene.phase_slide.set_target(1.0);
                        } else {
                            scene.phase_slide.snap(1.0);
                        }
                    }
                });
            }
            if id == PhaseNote && self.text.contains_key(&PhaseNote) {
                SCENE.with_borrow_mut(|scene| {
                    if let Some(scene) = scene {
                        if self.motion {
                            scene.phase_note_slide.snap(0.0);
                            scene.phase_note_slide.set_target(1.0);
                        } else {
                            scene.phase_note_slide.snap(1.0);
                        }
                    }
                });
            }
            if id == ActualBackend && self.text.contains_key(&ActualBackend) {
                SCENE.with_borrow_mut(|scene| {
                    if let Some(scene) = scene {
                        if self.motion {
                            scene.backend_fade.snap(0.0);
                            scene.backend_fade.set_target(1.0);
                        } else {
                            scene.backend_fade.snap(1.0);
                        }
                    }
                });
            }
            if id == Kernel && self.text.contains_key(&Kernel) {
                SCENE.with_borrow_mut(|scene| {
                    if let Some(scene) = scene {
                        if self.motion {
                            scene.kernel_fade.snap(0.0);
                            scene.kernel_fade.set_target(1.0);
                        } else {
                            scene.kernel_fade.snap(1.0);
                        }
                    }
                });
            }
            if id == Notice && !s.is_empty() {
                SCENE.with_borrow_mut(|scene| {
                    if let Some(scene) = scene {
                        if self.motion {
                            scene.notice_anim.snap(0.0);
                            scene.notice_anim.set_target(1.0);
                        } else {
                            scene.notice_anim.snap(1.0);
                        }
                    }
                });
            }
            SetWindowTextW(self.child(id), wide(s).as_ptr());
            self.text.insert(id, s.into());
            if matches!(
                id,
                Phase | PhaseNote | ActualBackend | Kernel | Notice | Shortcuts
            ) {
                InvalidateRect(self.child(id), null(), 0);
            }
        }
    }
    unsafe fn visible(&self, id: Id, show: bool) {
        let h = self.child(id);
        if (GetWindowLongW(h, GWL_STYLE) as u32 & WS_VISIBLE != 0) != show {
            ShowWindow(h, if show { SW_SHOWNA } else { SW_HIDE });
        }
    }
    unsafe fn enabled(&self, id: Id, on: bool) {
        let h = self.child(id);
        let was_on = IsWindowEnabled(h) != 0;
        if was_on != on {
            let target = if on { 1.0 } else { 0.0 };
            if !on {
                HOVERED_CONTROLS.with_borrow_mut(|m| {
                    m.insert(h as isize, false);
                });
            }
            SCENE.with_borrow_mut(|slot| {
                if let Some(s) = slot {
                    let is_first = !s.buttons.contains_key(&id);
                    let anim = s.buttons.entry(id).or_default();
                    if !on {
                        anim.hover.snap(0.0);
                        anim.press.snap(0.0);
                    }
                    if s.motion && !is_first {
                        anim.enabled_t.set_target(target);
                    } else {
                        anim.enabled_t.snap(target);
                    }
                }
            });
            EnableWindow(h, on as i32);
        }
    }
    unsafe fn end_fade(&mut self) {
        self.fade = None;
        dismiss_fade_surface();
    }
    unsafe fn start_fade(&mut self) {
        self.end_fade();
        if !self.motion || IsIconic(self.hwnd) != 0 {
            return;
        }
        let mut r = RECT::default();
        GetClientRect(self.hwnd, &mut r);
        if r.right <= 0 || r.bottom <= 0 {
            return;
        }
        let Some((center, scale)) = SCENE.with_borrow(|s| {
            s.as_ref()
                .map(|sc| (sc.theme_thumb_center(), sc.layout.scale))
        }) else {
            return;
        };
        let w = r.right;
        let h = r.bottom;
        let win_dc = GetDC(self.hwnd);
        if win_dc.is_null() {
            return;
        }
        let mem_dc = CreateCompatibleDC(win_dc);
        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: w,
                biHeight: -h,
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut bits_raw: *mut std::ffi::c_void = null_mut();
        let bmp = if mem_dc.is_null() {
            null_mut()
        } else {
            CreateDIBSection(mem_dc, &bmi, DIB_RGB_COLORS, &mut bits_raw, null_mut(), 0)
        };
        ReleaseDC(self.hwnd, win_dc);
        if mem_dc.is_null() || bmp.is_null() || bits_raw.is_null() {
            if !bmp.is_null() {
                DeleteObject(bmp);
            }
            if !mem_dc.is_null() {
                DeleteDC(mem_dc);
            }
            return;
        }
        let old = SelectObject(mem_dc, bmp);
        if old.is_null() || old as isize == -1 {
            DeleteObject(bmp);
            DeleteDC(mem_dc);
            return;
        }
        if PrintWindow(self.hwnd, mem_dc, 3) == 0 {
            SelectObject(mem_dc, old);
            DeleteObject(bmp);
            DeleteDC(mem_dc);
            return;
        }
        GdiFlush();
        let count = (w as usize).saturating_mul(h as usize);
        let bits = bits_raw as *mut u32;
        let dst_slice = std::slice::from_raw_parts_mut(bits, count);
        let mut src_pixels = Vec::with_capacity(count);
        for px in dst_slice.iter_mut() {
            let opaque = *px | 0xFF00_0000;
            *px = opaque;
            src_pixels.push(opaque);
        }

        let mut pt = POINT { x: 0, y: 0 };
        ClientToScreen(self.hwnd, &mut pt);
        if self.fade_overlay.is_null() {
            self.fade_overlay = CreateWindowExW(
                WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
                w!("JumpBotFade"),
                w!(""),
                WS_POPUP,
                pt.x,
                pt.y,
                w,
                h,
                self.hwnd,
                null_mut(),
                GetModuleHandleW(null()),
                null(),
            );
        }
        let overlay = self.fade_overlay;
        if overlay.is_null() {
            SelectObject(mem_dc, old);
            DeleteObject(bmp);
            DeleteDC(mem_dc);
            return;
        }
        let size = SIZE { cx: w, cy: h };
        let src_pt = POINT { x: 0, y: 0 };
        let blend = BLENDFUNCTION {
            BlendOp: AC_SRC_OVER as u8,
            BlendFlags: 0,
            SourceConstantAlpha: 255,
            AlphaFormat: AC_SRC_ALPHA as u8,
        };
        if UpdateLayeredWindow(
            overlay,
            null_mut(),
            &pt,
            &size,
            mem_dc,
            &src_pt,
            0,
            &blend,
            ULW_ALPHA,
        ) == 0
        {
            SelectObject(mem_dc, old);
            DeleteObject(bmp);
            DeleteDC(mem_dc);
            return;
        }
        FADE_SURFACE.with_borrow_mut(|slot| {
            *slot = Some(FadeSurface {
                overlay,
                dc: mem_dc,
                bmp,
                old,
                bits,
                w,
                h,
                src_pixels,
            });
        });
        ShowWindow(overlay, SW_SHOWNOACTIVATE);

        let max_r = [(0, 0), (w, 0), (0, h), (w, h)]
            .into_iter()
            .map(|(cx, cy)| {
                let dx = (cx - center.x) as f32;
                let dy = (cy - center.y) as f32;
                (dx * dx + dy * dy).sqrt()
            })
            .fold(1.0_f32, f32::max);
        let sc = scale.clamp(0.85, 2.0);
        let feather_half = (16.0 * sc).max(10.0);
        let ring_half = (12.0 * sc).max(8.0);
        let start_r = -feather_half - ring_half;
        self.fade = Some(Fade {
            overlay,
            start_ticks: QpcClock::now_ticks(),
            screen_pt: pt,
            center,
            max_r,
            feather_half,
            ring_half,
            w,
            h,
            prev_r: start_r,
            last_r: start_r,
        });
    }
    unsafe fn settle(&mut self) {
        let Some(stretch) = SCENE.with_borrow(|s| s.as_ref().map(|s| s.layout.stretch)) else {
            return;
        };
        if !self.motion {
            self.divider_springs = [None; 3];
            let changed = SCENE.with_borrow_mut(|slot| {
                let s = slot.as_mut()?;
                if s.layout.stretch == [0; 3] {
                    return None;
                }
                let old = s.layout;
                s.layout.stretch = [0; 3];
                Some((old, s.layout))
            });
            if let Some((old, layout)) = changed {
                place_controls(self.hwnd, layout, Some(old), false);
            }
            return;
        }
        for (i, &offset) in stretch.iter().enumerate() {
            if offset != 0 {
                let mut sp = Spring::snappy(offset as f32);
                sp.set_target(0.0);
                self.divider_springs[i] = Some(sp);
            } else {
                self.divider_springs[i] = None;
            }
        }
    }
    unsafe fn reset_divider(&mut self, d: Divider) {
        let target = DEFAULT_RATIOS[d as usize];
        if !self.motion {
            self.ratio_springs[d as usize] = None;
            let changed = SCENE.with_borrow_mut(|slot| {
                let s = slot.as_mut()?;
                let old = s.layout;
                s.layout.ratios[d as usize] = target;
                s.layout.stretch[d as usize] = 0;
                Some((old, s.layout))
            });
            if let Some((old, layout)) = changed {
                place_controls(self.hwnd, layout, Some(old), false);
            }
            return;
        }
        let cur = SCENE.with_borrow(|s| s.as_ref().map_or(target, |sc| sc.layout.ratios[d as usize]));
        if (cur - target).abs() > 0.002 {
            let mut sp = Spring::smooth(cur);
            sp.set_target(target);
            self.ratio_springs[d as usize] = Some(sp);
        }
    }
    unsafe fn layout(&mut self, ui: &Console) {
        let notice = !ui.notice.is_empty();
        let mut r = RECT::default();
        GetClientRect(self.hwnd, &mut r);
        if r.right <= 0 || r.bottom <= 0 {
            return;
        }
        let target_top = if notice { 178.0 } else { 144.0 };
        let first = SCENE.with_borrow(|s| s.is_none());
        if first || !self.motion {
            self.top.snap(target_top);
            if !self.motion {
                self.divider_springs = [None; 3];
                self.ratio_springs = [None; 3];
            }
        } else {
            self.top.set_target(target_top);
        }
        let top_px = self.top.value.round() as i32;
        let (top, tail) = log_position(self.child(Ledger));
        let dpi = GetDpiForWindow(self.hwnd);
        let thumb_target = if self.dark { 1.0 } else { 0.0 };
        let stage = sync_scene_stage_fields(ui, self.motion);
        let (layout, previous, old_fonts) = SCENE.with_borrow_mut(|slot| {
            let previous = slot.as_ref().map(|s| s.layout);
            let ratios = previous.map_or(self.initial_ratios, |l| l.ratios);
            let stretch = if self.motion {
                previous.map_or([0; 3], |l| l.stretch)
            } else {
                [0; 3]
            };
            let layout = Layout::new(r.right, r.bottom, dpi, top_px, ratios, stretch);
            let colors = Colors::new(self.dark);
            let old_fonts = if let Some(s) = slot {
                let changed = (s.font_scale - layout.scale).abs() > 1e-4;
                s.layout = layout;
                s.colors = colors;
                s.log_size = self.log_size;
                s.notice = notice;
                s.motion = self.motion;
                s.transition = self.transition;
                s.conn_pulse_active = stage.conn_pulse_active;
                if !self.motion {
                    s.charge_started = None;
                }
                if changed {
                    s.font_scale = layout.scale;
                }
                let tone_cols = s.phase_tone.colors(colors);
                s.phase_prev_colors = tone_cols;
                s.phase_target_colors = tone_cols;
                s.phase_blend.snap(1.0);
                if self.motion {
                    s.theme_thumb.set_target(thumb_target);
                } else {
                    s.theme_thumb.snap(thumb_target);
                    s.phase_slide.snap(1.0);
                    s.phase_note_slide.snap(1.0);
                    s.charging.snap(s.charging.target);
                    s.daemon_check.snap(s.daemon_check.target);
                    s.countdown_spring.snap(s.countdown_spring.target);
                    s.hit_gauge.snap(s.hit_gauge.target);
                    s.land_gauge.snap(s.land_gauge.target);
                    s.score_flash.snap(0.0);
                    s.jumps_flash.snap(0.0);
                    s.copy_flash.snap(s.copy_flash.target);
                    s.combo_open.snap(s.combo_open.target);
                    s.notice_anim.snap(1.0);
                    s.backend_fade.snap(1.0);
                    s.kernel_fade.snap(1.0);
                    s.combo_badge.snap(s.combo_badge.target);
                    s.stage_spot
                        .snap(s.stage_spot.x.target, s.stage_spot.y.target);
                    for h in &mut s.divider_hover {
                        h.snap(h.target);
                    }
                    for rl in s.rollers.values_mut() {
                        rl.snap();
                    }
                    for btn in s.buttons.values_mut() {
                        btn.snap();
                    }
                }
                changed.then(|| std::mem::replace(&mut s.fonts, Fonts::new(layout, self.log_size)))
            } else {
                let tone = PhaseTone::for_phase(&ui.phase, notice);
                let tone_cols = tone.colors(colors);
                let checked =
                    SendMessageW(self.child(Daemon), BM_GETCHECK, 0, 0) == BST_CHECKED as isize;
                let mut init_buttons = HashMap::new();
                for id in [Primary, Stop, Check, Backend, Daemon, LogCopy, LogSmaller, LogLarger] {
                    let mut a = painting::ButtonAnim::default();
                    let on = IsWindowEnabled(self.child(id)) != 0;
                    a.enabled_t.snap(if on { 1.0 } else { 0.0 });
                    init_buttons.insert(id, a);
                }
                *slot = Some(Scene {
                    layout,
                    colors,
                    fonts: Fonts::new(layout, self.log_size),
                    log_size: self.log_size,
                    motion: self.motion,
                    transition: self.transition,
                    frame_time: Instant::now(),
                    landing: None,
                    notice,
                    drag: None,
                    hovered_divider: None,
                    divider_hover: [Spring::hover(0.0); 3],
                    rollers: HashMap::new(),
                    buttons: init_buttons,
                    theme_thumb: Spring::bouncy(thumb_target),
                    charging: Spring::smooth(0.0),
                    charge_started: None,
                    daemon_check: Spring::elastic(if checked { 1.0 } else { 0.0 }),
                    phase_tone: tone,
                    phase_prev_colors: tone_cols,
                    phase_target_colors: tone_cols,
                    phase_blend: Spring::snappy(1.0),
                    phase_slide: Spring::snappy(1.0),
                    phase_note_slide: Spring::snappy(1.0),
                    phase_beacon_active: false,
                    top_sheen_active: false,
                    primary_live: false,
                    conn_state: stage.conn_state,
                    log_count: 0,
                    countdown_ratio: None,
                    countdown_spring: Spring::pulse(0.0),
                    hit_gauge: Spring::snappy(0.0),
                    land_gauge: Spring::snappy(0.0),
                    score_flash: Spring::pulse(0.0),
                    score_flash_strong: false,
                    jumps_flash: Spring::pulse(0.0),
                    copy_flash: Spring::snappy(0.0),
                    combo_open: Spring::snappy(0.0),
                    notice_anim: Spring::reveal(1.0),
                    backend_fade: Spring::snappy(1.0),
                    kernel_fade: Spring::snappy(1.0),
                    log_items: std::collections::VecDeque::new(),
                    fast_resize: false,
                    font_scale: layout.scale,
                    combo_streak: stage.combo_streak,
                    combo_badge: Spring::pop(if stage.combo_streak >= 2 { 1.0 } else { 0.0 }),
                    stage_spot: Spring2D::new(0.23, 0.72, 0.34, 0.90),
                    footer_telemetry: stage.footer_telemetry,
                    conn_pulse_active: stage.conn_pulse_active,
                    stage_alert: stage.stage_alert,
                });
                None
            };
            (layout, previous, old_fonts)
        });
        place_controls(
            self.hwnd,
            layout,
            previous,
            previous.is_none() || old_fonts.is_some(),
        );
        if previous.is_none() || old_fonts.is_some() || layout.scale != self.last_scale {
            self.last_scale = layout.scale;
            self.log_metrics();
            restore_log_position(self.child(Ledger), top, tail);
        }
        // Child windows may select the previous fonts until WM_SETFONT returns.
        drop(old_fonts);
    }
    unsafe fn sync_caption_colors(&mut self, mix: f32) -> bool {
        let light = Colors::new(false);
        let dark = Colors::new(true);
        let caption_bg = painting::lerp_color(light.header, dark.header, mix);
        let caption_fg = painting::lerp_color(light.ink, dark.ink, mix);
        let border_col = painting::lerp_color(light.rule, dark.rule, mix);
        if self.last_caption_colors == Some((caption_bg, caption_fg, border_col)) {
            return true;
        }
        let bg_res = DwmSetWindowAttribute(self.hwnd, 35, (&caption_bg as *const u32).cast(), 4);
        let _ = DwmSetWindowAttribute(self.hwnd, 36, (&caption_fg as *const u32).cast(), 4);
        let _ = DwmSetWindowAttribute(self.hwnd, 34, (&border_col as *const u32).cast(), 4);
        if bg_res == 0 {
            self.last_caption_colors = Some((caption_bg, caption_fg, border_col));
            true
        } else {
            false
        }
    }
    unsafe fn apply_theme(&mut self) {
        let theme = if self.dark {
            w!("DarkMode_Explorer")
        } else {
            w!("Explorer")
        };
        SetWindowTheme(self.child(Ledger), theme, null());
        let combo_theme = if self.dark {
            w!("DarkMode_CFD")
        } else {
            w!("CFD")
        };
        SetWindowTheme(self.child(Backend), combo_theme, null());
        let dark = self.dark as i32;
        if DwmSetWindowAttribute(self.hwnd, 20, (&dark as *const i32).cast(), 4) != 0 {
            let _ = DwmSetWindowAttribute(self.hwnd, 19, (&dark as *const i32).cast(), 4);
        }
        // Apply final target caption/border colors ONCE per theme switch instead of
        // spamming synchronous DwmSetWindowAttribute RPCs on every animation frame.
        if !self.sync_caption_colors(dark as f32) {
            SetWindowPos(
                self.hwnd,
                null_mut(),
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED,
            );
        }
    }
    unsafe fn log_metrics(&self) {
        let list = self.child(Ledger);
        let dc = GetDC(list);
        if dc.is_null() {
            return;
        }
        let font = SendMessageW(list, WM_GETFONT, 0, 0);
        let old = SelectObject(dc, font as HGDIOBJ);
        let mut tm = TEXTMETRICW::default();
        if GetTextMetricsW(dc, &mut tm) != 0 {
            let pad = (4.0 * self.last_scale.max(1.0)).round() as i32;
            let height = (tm.tmHeight + pad).clamp(1, 255);
            if SendMessageW(list, LB_GETITEMHEIGHT, 0, 0) != height as isize {
                SendMessageW(list, LB_SETITEMHEIGHT, 0, height as isize);
            }
        }
        SelectObject(dc, old);
        ReleaseDC(list, dc);
    }
    unsafe fn zoom_log(&mut self, delta: i32) {
        let (top, tail) = log_position(self.child(Ledger));
        self.log_size = (self.log_size + delta).clamp(10, 20);
        let (old, font) = SCENE.with_borrow_mut(|scene| {
            let scene = scene.as_mut().unwrap();
            scene.log_size = self.log_size;
            let font = Fonts::log(scene.layout, self.log_size);
            (std::mem::replace(&mut scene.fonts.log, font), font)
        });
        for id in [Ledger, Empty] {
            self.send(id, WM_SETFONT, font as usize, 1);
        }
        DeleteObject(old);
        self.log_metrics();
        restore_log_position(self.child(Ledger), top, tail);
        let allow_smaller = self.log_size > 10;
        let allow_larger = self.log_size < 20;
        if allow_smaller {
            self.enabled(LogSmaller, true);
        }
        if allow_larger {
            self.enabled(LogLarger, true);
        }
        if !allow_smaller {
            if GetFocus() == self.child(LogSmaller) {
                SetFocus(self.child(LogLarger));
            }
            self.enabled(LogSmaller, false);
        }
        if !allow_larger {
            if GetFocus() == self.child(LogLarger) {
                SetFocus(self.child(LogSmaller));
            }
            self.enabled(LogLarger, false);
        }
    }
    unsafe fn sync(&mut self, s: &Console) -> (AnimateMode, bool) {
        let dt = self.clock.tick(1.0 / 60.0);
        let (mode, dirty) = self.sync_step(s, dt, Instant::now());
        if mode == AnimateMode::Idle {
            self.clock.mark_idle();
        }
        (mode, dirty)
    }
    unsafe fn sync_step(&mut self, s: &Console, dt: f32, now: Instant) -> (AnimateMode, bool) {
        WAKE_PENDING.store(false, Ordering::Release);
        let notice = !s.notice.is_empty();
        if !SCENE.with_borrow(|scene| scene.as_ref().is_some_and(|v| v.notice == notice)) {
            self.layout(s);
        }
        if IsIconic(self.hwnd) != 0 && self.fade.is_some() {
            self.end_fade();
        }

        let active_drag = SCENE.with_borrow(|v| v.as_ref().and_then(|sc| sc.drag.map(|(d, _)| d)));
        if let Some(d) = active_drag {
            self.divider_springs[d as usize] = None;
            self.ratio_springs[d as usize] = None;
        }
        if !self.top.settled() {
            if self.motion {
                self.top.step(dt);
            } else {
                self.top.snap(self.top.target);
            }
        }
        let mut next_stretch = [0i32; 3];
        for (i, slot) in self.divider_springs.iter_mut().enumerate() {
            if let Some(sp) = slot {
                if !self.motion {
                    *slot = None;
                    next_stretch[i] = 0;
                } else {
                    sp.step(dt);
                    next_stretch[i] = sp.value.round() as i32;
                    if sp.settled() {
                        *slot = None;
                        next_stretch[i] = 0;
                    }
                }
            } else if let Some(d) = active_drag.filter(|&d| d as usize == i) {
                next_stretch[i] =
                    SCENE.with_borrow(|v| v.as_ref().map_or(0, |sc| sc.layout.stretch[d as usize]));
            }
        }
        let mut next_ratios = SCENE.with_borrow(|v| v.as_ref().map_or(self.initial_ratios, |sc| sc.layout.ratios));
        let mut ratio_changed = false;
        for (i, slot) in self.ratio_springs.iter_mut().enumerate() {
            if let Some(sp) = slot {
                if !self.motion {
                    *slot = None;
                } else {
                    sp.step(dt);
                    next_ratios[i] = sp.value;
                    ratio_changed = true;
                    if sp.settled() {
                        next_ratios[i] = sp.target;
                        *slot = None;
                    }
                }
            }
        }
        let next_top = self.top.value.round() as i32;
        let mut dirty_stretch = [false; 3];
        let mut top_changed = false;
        let mut stretch_changed = false;
        SCENE.with_borrow_mut(|v| {
            if let Some(sc) = v {
                top_changed = sc.layout.top != next_top;
                if sc.layout.stretch != next_stretch {
                    for (i, slot) in dirty_stretch.iter_mut().enumerate() {
                        *slot = sc.layout.stretch[i] != next_stretch[i];
                    }
                    stretch_changed = true;
                    if !top_changed && !ratio_changed {
                        sc.layout.stretch = next_stretch;
                    }
                }
            }
        });
        if top_changed || ratio_changed {
            let mut r = RECT::default();
            GetClientRect(self.hwnd, &mut r);
            if r.right > 0 && r.bottom > 0 {
                let dpi = GetDpiForWindow(self.hwnd);
                let mut layout_pair = None;
                let mut old_fonts = None;
                SCENE.with_borrow_mut(|v| {
                    if let Some(sc) = v {
                        let old = sc.layout;
                        let next = Layout::new(
                            r.right,
                            r.bottom,
                            dpi,
                            next_top,
                            next_ratios,
                            next_stretch,
                        );
                        if (next.scale - sc.font_scale).abs() > 1e-4 {
                            old_fonts = Some(std::mem::replace(
                                &mut sc.fonts,
                                Fonts::new(next, self.log_size),
                            ));
                            sc.font_scale = next.scale;
                        }
                        sc.layout = next;
                        layout_pair = Some((old, next));
                    }
                });
                if let Some((old, next)) = layout_pair {
                    place_controls(self.hwnd, next, Some(old), old_fonts.is_some());
                }
                drop(old_fonts);
            }
        } else if stretch_changed {
            for (d, changed) in [Divider::Columns, Divider::LeftRow, Divider::RightRow]
                .into_iter()
                .zip(dirty_stretch)
            {
                if changed {
                    let rect = SCENE.with_borrow(|v| {
                        v.as_ref().map(|sc| sc.layout.pixels(sc.layout.band(d)))
                    });
                    if let Some(rect) = rect {
                        InvalidateRect(self.hwnd, &rect, 0);
                    }
                }
            }
        }

        let daemon_checked =
            SendMessageW(self.child(Daemon), BM_GETCHECK, 0, 0) == BST_CHECKED as isize;
        let next_cd_ratio = if matches!(s.phase.as_str(), "countdown" | "resuming") {
            s.status["countdown_s"].as_f64().map(|v| {
                let v = v as f32;
                let max = self.countdown_max.get_or_insert(v.max(0.5));
                if v > *max {
                    *max = v;
                }
                (v / *max).clamp(0.0, 1.0)
            })
        } else {
            self.countdown_max = None;
            None
        };
        let charging_target = if s.is_charging() { 1.0 } else { 0.0 };
        let stage = sync_scene_stage_fields(s, self.motion);
        let target_tone = PhaseTone::for_phase(&s.phase, notice);
        let ambient_live = s.mode != Mode::Idle
            && matches!(target_tone, PhaseTone::Active | PhaseTone::Warm)
            && s.phase != "paused";
        let primary_live = s.mode == Mode::Live && s.phase != "paused";
        let hit_target = s.status["hit_rate"]
            .as_f64()
            .map_or(0.0, |v| (v as f32 / 100.0).clamp(0.0, 1.0));
        let land_target = s.status["landing_rate"]
            .as_f64()
            .map_or(0.0, |v| (v as f32 / 100.0).clamp(0.0, 1.0));
        let log_count = s.logs.len();
        let copy_active = self.copied_until.is_some_and(|until| now < until);
        if !copy_active {
            self.copied_until = None;
        }
        let next_score_val = s.status["score"].as_i64();
        let next_jumps_val = s.status["jumps"].as_i64();
        let score_delta = match (self.last_score_val, next_score_val) {
            (Some(prev), Some(next)) if next > prev => Some(next - prev),
            _ => None,
        };
        let jumps_bumped = matches!(
            (self.last_jumps_val, next_jumps_val),
            (Some(prev), Some(next)) if next > prev
        );
        self.last_score_val = next_score_val;
        self.last_jumps_val = next_jumps_val;

        let mut thumb_dirty = false;
        let mut thumb_moving = false;
        let mut buttons_moving = false;
        let mut dividers_moving = false;
        let mut daemon_dirty = false;
        let mut daemon_moving = false;
        let mut phase_dirty = false;
        let mut phase_moving = false;
        let mut phase_note_dirty = false;
        let mut phase_note_moving = false;
        let mut backend_dirty = false;
        let mut backend_moving = false;
        let mut kernel_dirty = false;
        let mut kernel_moving = false;
        let mut gauges_moving = false;
        let mut notice_dirty = false;
        let mut notice_moving = false;
        let mut combo_dirty = false;
        let mut combo_moving = false;
        let mut copy_dirty = false;
        let mut copy_moving = false;
        let mut score_dirty = false;
        let mut jumps_dirty = false;
        let mut flash_moving = false;
        let mut primary_pulse_dirty = false;
        let mut charging_moving = false;
        let mut combo_badge_moving = false;
        let mut stage_spot_moving = false;
        let mut dirty_dividers = [None; 3];
        let mut dirty_gauges: [Option<RECT>; 2] = [None; 2];
        let mut dirty_conn_dot = None;
        let mut dirty_footer_telemetry = None;
        let mut dirty_accent_bar = None;
        let mut dirty_activity_hdr = None;
        let mut dirty_rollers = Vec::new();
        let mut dirty_buttons = Vec::new();
        let mut dirty_entry_bars = None;
        let mut dirty_top_stripe = None;
        let mut dirty_diagram = None;
        let scene_moving = SCENE.with_borrow_mut(|v| {
            let scene = v.as_mut().unwrap();
            let previous = scene.frame_time;
            scene.frame_time = now;
            let changed = scene.landing != s.landed;
            scene.landing = s.landed;
            let entry_end = scene.transition + painting::ENTRY_DURATION;
            let end = scene
                .landing
                .map_or(entry_end, |j| entry_end.max(j.visual_end()));

            if scene.conn_state != stage.conn_state
                || scene.conn_pulse_active != stage.conn_pulse_active
            {
                scene.conn_state = stage.conn_state;
                scene.conn_pulse_active = stage.conn_pulse_active;
                dirty_conn_dot = Some(scene.layout.conn_dot_pixels());
                self.last_conn_paint = now;
            } else if scene.conn_pulse_active
                && now.saturating_duration_since(self.last_conn_paint)
                    >= Duration::from_millis(13)
            {
                dirty_conn_dot = Some(scene.layout.conn_dot_pixels());
                self.last_conn_paint = now;
            }

            let mut stage_visual_dirty = false;
            let mut accent_tip_dirty = false;
            if scene.combo_streak != stage.combo_streak {
                let prev_streak = scene.combo_streak;
                if (prev_streak >= 2) != (stage.combo_streak >= 2) {
                    accent_tip_dirty = true;
                }
                scene.combo_streak = stage.combo_streak;
                let badge_target = if stage.combo_streak >= 2 { 1.0 } else { 0.0 };
                if scene.motion {
                    if stage.combo_streak >= 2 && stage.combo_streak > prev_streak {
                        if prev_streak < 2 {
                            scene.combo_badge.snap(0.0);
                        }
                        scene.combo_badge.set_target(1.0);
                        scene.combo_badge.impulse(3.8);
                    } else {
                        scene.combo_badge.set_target(badge_target);
                    }
                } else {
                    scene.combo_badge.snap(badge_target);
                }
                stage_visual_dirty = true;
            }
            if !scene.combo_badge.settled() {
                if scene.motion {
                    scene.combo_badge.step(dt);
                } else {
                    scene.combo_badge.snap(scene.combo_badge.target);
                }
                stage_visual_dirty = true;
                combo_badge_moving = scene.motion && !scene.combo_badge.settled();
            }
            let (spot_tx, spot_ty) = if s.mode == Mode::Live {
                let pose = scene.landing.map_or_else(Pose::default, |j| {
                    if scene.motion {
                        j.pose(now)
                    } else {
                        j.rest()
                    }
                });
                (
                    (0.23 + 0.54 * pose.along).clamp(0.05, 0.95),
                    (0.72 - 0.17 * pose.along).clamp(0.15, 0.92),
                )
            } else {
                (0.23, 0.72)
            };
            if (scene.stage_spot.x.target - spot_tx).abs() > 1e-3
                || (scene.stage_spot.y.target - spot_ty).abs() > 1e-3
            {
                if scene.motion {
                    scene.stage_spot.set_target(spot_tx, spot_ty);
                } else {
                    scene.stage_spot.snap(spot_tx, spot_ty);
                    stage_visual_dirty = true;
                }
            }
            if !scene.stage_spot.settled() {
                if scene.motion {
                    scene.stage_spot.step(dt);
                } else {
                    scene.stage_spot.snap(spot_tx, spot_ty);
                }
                stage_visual_dirty = true;
                stage_spot_moving = scene.motion && !scene.stage_spot.settled();
            }
            let mut telemetry_dirty = false;
            if scene.stage_alert != stage.stage_alert {
                scene.stage_alert = stage.stage_alert;
                stage_visual_dirty = true;
                accent_tip_dirty = true;
                if !stage.footer_telemetry.is_empty() || !scene.footer_telemetry.is_empty() {
                    telemetry_dirty = true;
                }
            }
            if scene.footer_telemetry != stage.footer_telemetry {
                scene.footer_telemetry = stage.footer_telemetry;
                telemetry_dirty = true;
            }
            if telemetry_dirty {
                dirty_footer_telemetry = Some(scene.layout.footer_telemetry_pixels());
            }

            if scene.log_count != log_count {
                scene.log_count = log_count;
                dirty_activity_hdr = Some(scene.layout.activity_header_pixels());
            }

            if (scene.hit_gauge.target - hit_target).abs() > 0.001 {
                if scene.motion {
                    scene.hit_gauge.set_target(hit_target);
                } else {
                    scene.hit_gauge.snap(hit_target);
                    dirty_gauges[0] = Some(scene.layout.metric_gauge_pixels(Hit));
                }
            }
            if !scene.hit_gauge.settled() {
                if scene.motion {
                    scene.hit_gauge.step(dt);
                } else {
                    scene.hit_gauge.snap(hit_target);
                }
                dirty_gauges[0] = Some(scene.layout.metric_gauge_pixels(Hit));
                if !scene.hit_gauge.settled() {
                    gauges_moving = true;
                }
            }
            if (scene.land_gauge.target - land_target).abs() > 0.001 {
                if scene.motion {
                    scene.land_gauge.set_target(land_target);
                } else {
                    scene.land_gauge.snap(land_target);
                    dirty_gauges[1] = Some(scene.layout.metric_gauge_pixels(Land));
                }
            }
            if !scene.land_gauge.settled() {
                if scene.motion {
                    scene.land_gauge.step(dt);
                } else {
                    scene.land_gauge.snap(land_target);
                }
                dirty_gauges[1] = Some(scene.layout.metric_gauge_pixels(Land));
                if !scene.land_gauge.settled() {
                    gauges_moving = true;
                }
            }

            if !scene.phase_note_slide.settled() {
                if scene.motion {
                    scene.phase_note_slide.step(dt);
                } else {
                    scene.phase_note_slide.snap(1.0);
                }
                phase_note_dirty = true;
                phase_note_moving = !scene.phase_note_slide.settled();
            }
            if !scene.backend_fade.settled() {
                if scene.motion {
                    scene.backend_fade.step(dt);
                } else {
                    scene.backend_fade.snap(1.0);
                }
                backend_dirty = true;
                backend_moving = !scene.backend_fade.settled();
            }
            if !scene.kernel_fade.settled() {
                if scene.motion {
                    scene.kernel_fade.step(dt);
                } else {
                    scene.kernel_fade.snap(1.0);
                }
                kernel_dirty = true;
                kernel_moving = !scene.kernel_fade.settled();
            }

            if s.is_charging() {
                if changed || scene.charge_started.is_none() {
                    scene.charge_started = Some(now);
                }
            } else {
                scene.charge_started = None;
            }

            if scene.top_sheen_active != ambient_live {
                scene.top_sheen_active = ambient_live;
                dirty_top_stripe = Some(scene.layout.top_stripe_pixels());
            }
            if scene.phase_beacon_active != ambient_live {
                scene.phase_beacon_active = ambient_live;
                phase_dirty = true;
            }
            if scene.primary_live != primary_live {
                scene.primary_live = primary_live;
                primary_pulse_dirty = true;
            }

            if (scene.charging.target - charging_target).abs() > 0.01 {
                if scene.motion {
                    scene.charging.set_target(charging_target);
                } else {
                    scene.charging.snap(charging_target);
                    accent_tip_dirty = true;
                }
            }
            let charge_changed = (scene.charging.value - charging_target).abs() > 0.01;
            let charge_settling = !scene.charging.settled();
            let charge_pulsing = scene.motion && s.is_charging() && !charge_settling;
            if charge_settling {
                let was_charged = scene.charging.value > 0.02;
                if scene.motion {
                    scene.charging.step(dt);
                } else {
                    scene.charging.snap(charging_target);
                }
                if was_charged != (scene.charging.value > 0.02) {
                    accent_tip_dirty = true;
                }
            }
            charging_moving = scene.motion && (!scene.charging.settled() || s.is_charging());

            // Include the first tick past the deadline so the resting frame is painted.
            // Run charging & ambient breathing pulses at smooth 60 FPS (exact divisor of 120/240 Hz).
            if scene.motion && previous < entry_end {
                dirty_entry_bars = Some(scene.layout.entry_bar_pixels());
                dirty_diagram = Some(scene.layout.diagram_pixels());
            } else if changed
                || charge_settling
                || (!scene.motion && charge_changed)
                || stage_visual_dirty
                || (scene.motion && previous < end)
            {
                dirty_diagram = Some(scene.layout.diagram_pixels());
            } else if charge_pulsing
                && now.saturating_duration_since(self.last_charge_paint)
                    >= Duration::from_millis(13)
            {
                dirty_diagram = Some(scene.layout.diagram_pixels());
                self.last_charge_paint = now;
            }

            if scene.motion
                && ambient_live
                && dirty_entry_bars.is_none()
                && previous >= entry_end
                && now.saturating_duration_since(self.last_top_sheen_paint)
                    >= Duration::from_millis(13)
            {
                dirty_top_stripe = Some(scene.layout.top_stripe_pixels());
                self.last_top_sheen_paint = now;
            }
            if scene.motion
                && ambient_live
                && !phase_dirty
                && now.saturating_duration_since(self.last_beacon_paint)
                    >= Duration::from_millis(13)
            {
                phase_dirty = true;
                self.last_beacon_paint = now;
            }
            if scene.motion
                && primary_live
                && now.saturating_duration_since(self.last_primary_paint)
                    >= Duration::from_millis(13)
            {
                primary_pulse_dirty = true;
                self.last_primary_paint = now;
            }

            if let Some(delta) = score_delta {
                if scene.motion {
                    scene.score_flash_strong = delta >= 2;
                    scene.score_flash.snap(1.0);
                    scene.score_flash.set_target(0.0);
                    score_dirty = true;
                }
            }
            if !scene.score_flash.settled() {
                if scene.motion {
                    scene.score_flash.step(dt);
                } else {
                    scene.score_flash.snap(0.0);
                }
                score_dirty = true;
            }
            if jumps_bumped && scene.motion {
                scene.jumps_flash.snap(1.0);
                scene.jumps_flash.set_target(0.0);
                jumps_dirty = true;
            }
            if !scene.jumps_flash.settled() {
                if scene.motion {
                    scene.jumps_flash.step(dt);
                } else {
                    scene.jumps_flash.snap(0.0);
                }
                jumps_dirty = true;
            }
            flash_moving = !scene.score_flash.settled() || !scene.jumps_flash.settled();

            let copy_target = if copy_active { 1.0 } else { 0.0 };
            if (scene.copy_flash.target - copy_target).abs() > 0.01 {
                if scene.motion {
                    scene.copy_flash.set_target(copy_target);
                } else {
                    scene.copy_flash.snap(copy_target);
                    copy_dirty = true;
                }
            }
            if !scene.copy_flash.settled() {
                if scene.motion {
                    scene.copy_flash.step(dt);
                } else {
                    scene.copy_flash.snap(copy_target);
                }
                copy_dirty = true;
                copy_moving = !scene.copy_flash.settled();
            }

            if !scene.combo_open.settled() {
                if scene.motion {
                    scene.combo_open.step(dt);
                } else {
                    scene.combo_open.snap(scene.combo_open.target);
                }
                combo_dirty = true;
                combo_moving = !scene.combo_open.settled();
            }

            if !scene.notice_anim.settled() {
                if scene.motion {
                    scene.notice_anim.step(dt);
                } else {
                    scene.notice_anim.snap(1.0);
                }
                notice_dirty = true;
                notice_moving = !scene.notice_anim.settled();
            }

            let d_target = if daemon_checked { 1.0 } else { 0.0 };
            if (scene.daemon_check.target - d_target).abs() > 0.01 {
                if scene.motion {
                    scene.daemon_check.set_target(d_target);
                } else {
                    scene.daemon_check.snap(d_target);
                    daemon_dirty = true;
                }
            }
            if !scene.daemon_check.settled() {
                if scene.motion {
                    scene.daemon_check.step(dt);
                } else {
                    scene.daemon_check.snap(d_target);
                }
                daemon_dirty = true;
                daemon_moving = !scene.daemon_check.settled();
            }

            if scene.phase_tone != target_tone {
                if (scene.phase_tone == PhaseTone::Idle) != (target_tone == PhaseTone::Idle) {
                    accent_tip_dirty = true;
                }
                scene.phase_prev_colors = scene.current_phase_colors();
                scene.phase_tone = target_tone;
                scene.phase_target_colors = target_tone.colors(scene.colors);
                if scene.motion {
                    scene.phase_blend.snap(0.0);
                    scene.phase_blend.set_target(1.0);
                } else {
                    scene.phase_blend.snap(1.0);
                }
                phase_dirty = true;
            }
            if accent_tip_dirty && dirty_entry_bars.is_none() {
                dirty_accent_bar = Some(scene.layout.entry_bar_pixels()[2]);
            }
            if !scene.phase_blend.settled() {
                if scene.motion {
                    scene.phase_blend.step(dt);
                } else {
                    scene.phase_blend.snap(1.0);
                }
                phase_dirty = true;
            }
            if !scene.phase_slide.settled() {
                if scene.motion {
                    scene.phase_slide.step(dt);
                } else {
                    scene.phase_slide.snap(1.0);
                }
                phase_dirty = true;
            }
            if scene.countdown_ratio != next_cd_ratio {
                if let Some(r) = next_cd_ratio {
                    if scene.countdown_ratio.is_none() || !scene.motion {
                        scene.countdown_spring.snap(r);
                    } else {
                        scene.countdown_spring.set_target(r);
                    }
                } else {
                    scene.countdown_spring.snap(0.0);
                }
                scene.countdown_ratio = next_cd_ratio;
                phase_dirty = true;
            }
            if !scene.countdown_spring.settled() {
                if scene.motion {
                    scene.countdown_spring.step(dt);
                } else {
                    scene.countdown_spring.snap(scene.countdown_spring.target);
                }
                phase_dirty = true;
            }
            phase_moving = !scene.phase_blend.settled()
                || !scene.phase_slide.settled()
                || !scene.countdown_spring.settled();

            for (i, d) in [Divider::Columns, Divider::LeftRow, Divider::RightRow]
                .into_iter()
                .enumerate()
            {
                if !scene.divider_hover[i].settled() {
                    if scene.motion {
                        scene.divider_hover[i].step(dt);
                    } else {
                        scene.divider_hover[i].snap(scene.divider_hover[i].target);
                    }
                    let mut r = scene.layout.pixels(scene.layout.band(d));
                    let pad = scene.layout.px(2).max(2);
                    r.left -= pad;
                    r.top -= pad;
                    r.right += pad;
                    r.bottom += pad;
                    dirty_dividers[i] = Some(r);
                    if !scene.divider_hover[i].settled() {
                        dividers_moving = true;
                    }
                }
            }

            if !scene.theme_thumb.settled() {
                if scene.motion {
                    scene.theme_thumb.step(dt);
                } else {
                    scene.theme_thumb.snap(scene.theme_thumb.target);
                }
                thumb_dirty = true;
                thumb_moving = !scene.theme_thumb.settled();
            }
            for (&id, btn) in &mut scene.buttons {
                if btn.active() {
                    if scene.motion {
                        btn.step(dt);
                    } else {
                        btn.snap();
                    }
                    dirty_buttons.push(id);
                    if btn.active() {
                        buttons_moving = true;
                    }
                }
            }
            for (&id, roller) in &mut scene.rollers {
                if roller.active() {
                    if scene.motion {
                        roller.step(dt);
                    } else {
                        roller.snap();
                    }
                    dirty_rollers.push(id);
                }
            }
            scene.motion && scene.frame_time < end
        });
        let cursor_mask = DIRTY_CURSOR_MASK.replace(0);
        if cursor_mask != 0 {
            if self.motion && IsIconic(self.hwnd) == 0 {
                self.cursor_active_until = Some(now + Duration::from_millis(80));
            } else {
                self.cursor_active_until = None;
            }
            for &(id, _) in IDS {
                if cursor_mask & id_bit(id) != 0 {
                    if id == Theme {
                        thumb_dirty = true;
                    } else if !dirty_buttons.contains(&id) {
                        dirty_buttons.push(id);
                    }
                }
            }
        } else if self.cursor_active_until.is_some_and(|until| now >= until)
            || !self.motion
            || IsIconic(self.hwnd) != 0
        {
            self.cursor_active_until = None;
        }
        let cursor_tracking = self.cursor_active_until.is_some();
        let mut any_dirty = top_changed || ratio_changed || stretch_changed;
        for rect in dirty_dividers.into_iter().flatten() {
            InvalidateRect(self.hwnd, &rect, 0);
            any_dirty = true;
        }
        for rect in dirty_gauges.into_iter().flatten() {
            InvalidateRect(self.hwnd, &rect, 0);
            any_dirty = true;
        }
        if let Some(dot) = dirty_conn_dot {
            InvalidateRect(self.hwnd, &dot, 0);
            any_dirty = true;
        }
        if let Some(tel) = dirty_footer_telemetry {
            InvalidateRect(self.hwnd, &tel, 0);
            any_dirty = true;
        }
        if let Some(bar) = dirty_accent_bar {
            InvalidateRect(self.hwnd, &bar, 0);
            any_dirty = true;
        }
        if let Some(hdr) = dirty_activity_hdr {
            InvalidateRect(self.hwnd, &hdr, 0);
            any_dirty = true;
        }
        if let Some(bars) = dirty_entry_bars {
            for bar in bars {
                InvalidateRect(self.hwnd, &bar, 0);
            }
            any_dirty = true;
        } else if let Some(stripe) = dirty_top_stripe {
            InvalidateRect(self.hwnd, &stripe, 0);
            any_dirty = true;
        }
        if let Some(board) = dirty_diagram {
            InvalidateRect(self.hwnd, &board, 0);
            any_dirty = true;
        }
        if thumb_dirty {
            InvalidateRect(self.child(Theme), null(), 0);
            any_dirty = true;
        }
        for (id, dirty) in [
            (Daemon, daemon_dirty),
            (Phase, phase_dirty),
            (PhaseNote, phase_note_dirty),
            (ActualBackend, backend_dirty),
            (Kernel, kernel_dirty),
            (Notice, notice_dirty && notice),
            (Backend, combo_dirty),
            (LogCopy, copy_dirty),
            (Primary, primary_pulse_dirty),
            (Score, score_dirty),
            (Jumps, jumps_dirty),
        ] {
            if dirty && !dirty_buttons.contains(&id) && !dirty_rollers.contains(&id) {
                InvalidateRect(self.child(id), null(), 0);
                any_dirty = true;
            }
        }
        for id in dirty_buttons.into_iter().chain(dirty_rollers) {
            if id != Theme {
                InvalidateRect(self.child(id), null(), 0);
                any_dirty = true;
            }
        }

        let mut end_fade = false;
        if let Some(fade) = &mut self.fade {
            let alive = FADE_SURFACE.with_borrow(Option::is_some);
            let elapsed = self.clock.elapsed_since(fade.start_ticks);
            if !alive || !self.motion || !fade.step(elapsed, true) {
                end_fade = true;
            }
        }
        if end_fade {
            self.end_fade();
        }

        let (phase, note) = s.labels();
        self.text(Phase, phase);
        self.text(PhaseNote, note);
        self.text(Notice, &s.notice);
        self.visible(Notice, notice);
        self.text(
            Theme,
            if self.dark {
                "浅色模式"
            } else {
                "深色模式"
            },
        );
        self.text(Primary, s.primary_label());
        self.enabled(Primary, s.primary_enabled());
        self.enabled(Stop, s.mode == Mode::Live);
        self.enabled(Check, s.ready && s.mode == Mode::Idle);
        self.enabled(Backend, s.mode == Mode::Idle);
        self.enabled(Daemon, s.mode == Mode::Idle);
        self.enabled(LogCopy, !s.logs.is_empty());
        let copy_label = if copy_active { "已复制" } else { "复制" };
        self.text(LogCopy, copy_label);
        let st = &s.status;
        for (id, key) in [
            (Score, "score"),
            (Jumps, "jumps"),
            (Hit, "hit_rate"),
            (Land, "landing_rate"),
        ] {
            let text = st[key].as_f64().map(|v| {
                if matches!(id, Hit | Land) {
                    format!("{v:.1}%")
                } else {
                    format!("{v:.0}")
                }
            });
            self.text(id, text.as_deref().unwrap_or("—"));
        }
        let elapsed_sec = s.elapsed(now).map(|v| v as u64);
        if self.last_elapsed_sec != Some(elapsed_sec) {
            self.last_elapsed_sec = Some(elapsed_sec);
            match elapsed_sec {
                Some(n) => self.text(
                    Elapsed,
                    &format!("{:02}:{:02}:{:02}", n / 3600, n / 60 % 60, n % 60),
                ),
                None => self.text(Elapsed, "—"),
            }
        }
        self.text(
            ActualBackend,
            match st["mask_backend"].as_str() {
                Some("pending") => "等待首帧",
                Some("cuda" | "gpu") => "CUDA",
                Some("simd") => "CPU SIMD",
                Some("cpu") => "CPU",
                Some("opencl") => "OpenCL",
                _ => "—",
            },
        );
        self.text(
            Kernel,
            if st["background_kernel"] == "rust" {
                "Rust"
            } else {
                "—"
            },
        );
        self.text(
            Shortcuts,
            &format!(
                "{} 暂停  /  F8 停止",
                st["pause_hotkey"].as_str().unwrap_or("Alt+P")
            ),
        );
        self.text(Window, &s.window());
        self.text(
            Countdown,
            &st["countdown_s"]
                .as_f64()
                .filter(|_| matches!(s.phase.as_str(), "countdown" | "resuming"))
                .map(|v| format!("{v:.1} s"))
                .unwrap_or_else(|| "—".into()),
        );
        if self.log_epoch != s.log_epoch || self.log_sequence > s.log_sequence {
            self.send(Ledger, LB_RESETCONTENT, 0, 0);
            self.log_sequence = 0;
            self.log_epoch = s.log_epoch;
            SCENE.with_borrow_mut(|v| {
                if let Some(sc) = v {
                    sc.log_items.clear();
                }
            });
        }
        if self.log_sequence < s.log_sequence {
            let (top, tail) = log_position(self.child(Ledger));
            let delta = (s.log_sequence - self.log_sequence).min(s.logs.len() as u64) as usize;
            let mut removed = 0;
            let start_seq = s.log_sequence.saturating_sub(delta as u64);
            for (idx, line) in s.logs.iter().skip(s.logs.len() - delta).enumerate() {
                if self.send(Ledger, LB_GETCOUNT, 0, 0) >= 60 {
                    self.send(Ledger, LB_DELETESTRING, 0, 0);
                    removed += 1;
                }
                self.wide_scratch.clear();
                self.wide_scratch.extend(line.encode_utf16());
                self.wide_scratch.push(0);
                self.send(
                    Ledger,
                    LB_ADDSTRING,
                    0,
                    self.wide_scratch.as_ptr() as isize,
                );
                let seq = start_seq + idx as u64 + 1;
                let tone = LogTone::classify(line);
                SCENE.with_borrow_mut(|v| {
                    if let Some(sc) = v {
                        if sc.log_items.len() == 60 {
                            sc.log_items.pop_front();
                        }
                        sc.log_items.push_back((seq, now, tone));
                    }
                });
            }
            restore_log_position(self.child(Ledger), (top - removed).max(0), tail);
            self.log_sequence = s.log_sequence;
        }
        self.visible(Ledger, !s.logs.is_empty());
        self.visible(Empty, s.logs.is_empty());
        let mut fading_indices = Vec::new();
        SCENE.with_borrow(|sc| {
            if let Some(sc) = sc.as_ref().filter(|sc| sc.motion && !s.logs.is_empty()) {
                for (idx, (_, added_at, _)) in sc.log_items.iter().enumerate() {
                    if now.saturating_duration_since(*added_at) < Duration::from_millis(280) {
                        fading_indices.push(idx);
                    }
                }
            }
        });
        let logs_fading = !fading_indices.is_empty();
        if logs_fading {
            any_dirty = true;
            let list = self.child(Ledger);
            let mut fallback = false;
            for idx in fading_indices {
                let mut item_rect = RECT::default();
                if SendMessageW(
                    list,
                    LB_GETITEMRECT,
                    idx,
                    (&mut item_rect as *mut RECT) as isize,
                ) != LB_ERR as isize
                {
                    InvalidateRect(list, &item_rect, 0);
                } else {
                    fallback = true;
                }
            }
            if fallback {
                InvalidateRect(list, null(), 0);
            }
        }

        let rollers_active = SCENE.with_borrow(|sc| {
            sc.as_ref()
                .is_some_and(|sc| sc.rollers.values().any(Roller::active))
        });
        let buttons_active = buttons_moving
            || SCENE.with_borrow(|sc| {
                sc.as_ref()
                    .is_some_and(|sc| sc.buttons.values().any(|b| b.active()))
            });
        let active_motion = scene_moving
            || daemon_moving
            || phase_moving
            || phase_note_moving
            || backend_moving
            || kernel_moving
            || gauges_moving
            || notice_moving
            || combo_moving
            || combo_badge_moving
            || stage_spot_moving
            || copy_moving
            || flash_moving
            || dividers_moving
            || logs_fading
            || rollers_active
            || thumb_moving
            || buttons_active
            || cursor_tracking
            || !self.top.settled()
            || self.divider_springs.iter().any(Option::is_some)
            || self.ratio_springs.iter().any(Option::is_some)
            || self.fade.is_some();
        let charge_settling = SCENE.with_borrow(|sc| {
            sc.as_ref()
                .is_some_and(|sc| sc.motion && !sc.charging.settled())
        });
        let ambient_pulsing =
            self.motion && (ambient_live || primary_live || stage.conn_pulse_active);
        let anim_mode = if IsIconic(self.hwnd) != 0 {
            AnimateMode::Idle
        } else if active_motion || charge_settling {
            AnimateMode::Active
        } else if charging_moving || ambient_pulsing {
            AnimateMode::Pulse
        } else {
            AnimateMode::Idle
        };
        let interval = if anim_mode != AnimateMode::Idle {
            0
        } else if s.mode != Mode::Idle {
            80
        } else if self.copied_until.is_some() {
            120
        } else {
            0
        };
        if self.timer != interval {
            KillTimer(self.hwnd, 1);
            if interval != 0 {
                SetTimer(self.hwnd, 1, interval, None);
            }
            self.timer = interval;
        }
        (anim_mode, any_dirty)
    }
}
impl Drop for View {
    fn drop(&mut self) {
        unsafe {
            self.end_fade();
            if !self.fade_overlay.is_null() {
                DestroyWindow(self.fade_overlay);
                self.fade_overlay = null_mut();
            }
            for &(id, _) in IDS {
                let h = self.child(id);
                if !h.is_null() {
                    let _ = self.annotations.ClearHwndProps(
                        ComHwnd(h),
                        OBJID_CLIENT as u32,
                        0,
                        &[AutomationId_Property_GUID, PROPID_ACC_NAME],
                    );
                }
            }
            DestroyWindow(self.hwnd);
            SCENE.with_borrow_mut(|s| *s = None);
            painting::release_buffers();
            CONTROL_PROCS.with_borrow_mut(HashMap::clear);
            HOVERED_CONTROLS.with_borrow_mut(HashMap::clear);
            DIRTY_CURSOR_MASK.set(0);
            WAKE_PENDING.store(false, Ordering::Release);
            if !self.font_resource.is_null() {
                RemoveFontMemResourceEx(self.font_resource);
            }
        }
    }
}
pub fn run(mut host: Host) -> Result<(), Box<dyn std::error::Error>> {
    unsafe {
        SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        CoInitializeEx(None, COINIT_APARTMENTTHREADED).ok()?;
        struct Com;
        impl Drop for Com {
            fn drop(&mut self) {
                unsafe { CoUninitialize() }
            }
        }
        let _com = Com;
        let prefs = UiPrefs::load();
        let instance = GetModuleHandleW(null());
        let class = w!("JumpBotConsole");
        // Icon group 1 also supplies the executable icon used by the Windows shell.
        let icon = LoadIconW(instance, std::ptr::without_provenance(1));
        if icon.is_null() {
            return Err(io::Error::last_os_error().into());
        }
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            style: CS_DBLCLKS,
            hIcon: icon,
            lpfnWndProc: Some(wndproc),
            hInstance: instance,
            lpszClassName: class,
            hCursor: LoadCursorW(null_mut(), IDC_ARROW),
            ..Default::default()
        };
        if RegisterClassExW(&wc) == 0 {
            return Err(io::Error::last_os_error().into());
        }
        let fade_wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(fade_wndproc),
            hInstance: instance,
            lpszClassName: w!("JumpBotFade"),
            ..Default::default()
        };
        if RegisterClassExW(&fade_wc) == 0 {
            return Err(io::Error::last_os_error().into());
        }
        let dpi = GetDpiForSystem() as i32;
        let hwnd = CreateWindowExW(
            WS_EX_CONTROLPARENT,
            class,
            w!("跳一跳控制台 / JumpBot"),
            WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            (prefs.width * dpi / 96).min(GetSystemMetrics(SM_CXSCREEN)),
            (prefs.height * dpi / 96).min(GetSystemMetrics(SM_CYSCREEN) - 50),
            null_mut(),
            null_mut(),
            instance,
            null(),
        );
        if hwnd.is_null() {
            return Err(io::Error::last_os_error().into());
        }
        let mut v = View::new(hwnd, &prefs)?;
        host.notifier = Some(WorkerNotifier::new(hwnd));
        v.apply_theme();
        let mut animating = v.sync(&host.ui).0;
        // Keep the window cloaked (DWMWA_CLOAK = 13) until the first complete frame is
        // painted, so it never flashes an unpainted (white) client area on open.
        let cloak = 1i32;
        let cloaked =
            DwmSetWindowAttribute(hwnd, 13, (&cloak as *const i32).cast(), 4) == 0;
        ShowWindow(hwnd, SW_SHOWNORMAL);
        RedrawWindow(
            hwnd,
            null(),
            null_mut(),
            RDW_INVALIDATE | RDW_ERASE | RDW_FRAME | RDW_ALLCHILDREN | RDW_UPDATENOW,
        );
        if cloaked {
            let uncloak = 0i32;
            DwmSetWindowAttribute(hwnd, 13, (&uncloak as *const i32).cast(), 4);
        }
        let mut last_poll = Instant::now();
        let mut msg = MSG::default();
        let handle_msg = |msg: &MSG,
                          v: &mut View,
                          host: &mut Host,
                          last_poll: &mut Instant|
         -> bool {
            if msg.message == WM_KEYDOWN && msg.wParam == VK_ESCAPE as usize && GetCapture() == hwnd
            {
                end_drag(hwnd);
                return false;
            }
            match (msg.hwnd == hwnd, msg.message) {
                (true, ACTION) if !host.closing => {
                    let Some(id) = Id::from_raw(msg.wParam) else {
                        return false;
                    };
                    if v.child(id) != msg.lParam as HWND || IsWindowEnabled(v.child(id)) == 0 {
                        return false;
                    }
                    if matches!(id, Primary | Stop | Check | LogCopy | LogSmaller | LogLarger) {
                        SCENE.with_borrow_mut(|slot| {
                            if let Some(s) = slot {
                                s.buttons.entry(id).or_default().trigger_flash(v.motion);
                            }
                        });
                        InvalidateRect(v.child(id), null(), 0);
                    }
                    match id {
                        Primary => {
                            let index = v.send(Backend, CB_GETCURSEL, 0, 0) as usize;
                            if index < BACKENDS.len() {
                                host.primary(
                                    index,
                                    v.send(Daemon, BM_GETCHECK, 0, 0) == BST_CHECKED as isize,
                                );
                                *last_poll = Instant::now();
                            }
                        }
                        LogCopy => {
                            let text = host
                                .ui
                                .logs
                                .iter()
                                .cloned()
                                .collect::<Vec<_>>()
                                .join("\r\n");
                            if copy_to_clipboard(hwnd, &text) {
                                v.copied_until =
                                    Some(Instant::now() + Duration::from_millis(1200));
                            }
                        }
                        LogSmaller => v.zoom_log(-1),
                        LogLarger => v.zoom_log(1),
                        Stop => host.stop(),
                        Check => {
                            host.start(2, false, true);
                            *last_poll = Instant::now();
                        }
                        Theme => {
                            v.start_fade();
                            v.dark = !v.dark;
                            v.apply_theme();
                            v.manual = true;
                            v.transition = Instant::now();
                            v.layout(&host.ui);
                            RedrawWindow(
                                hwnd,
                                null(),
                                null_mut(),
                                RDW_INVALIDATE
                                    | RDW_ERASE
                                    | RDW_FRAME
                                    | RDW_UPDATENOW
                                    | RDW_ALLCHILDREN,
                            );
                            // Re-stamp reveal start & frame clock AFTER synchronous redraw so
                            // frame 1 always starts at t = 0 with zero dropped frames.
                            let t0 = QpcClock::now_ticks();
                            if let Some(fade) = v.fade.as_mut() {
                                fade.start_ticks = t0;
                            }
                            let now = Instant::now();
                            v.transition = now;
                            SCENE.with_borrow_mut(|slot| {
                                if let Some(s) = slot {
                                    s.transition = now;
                                }
                            });
                            v.clock.reset_to(t0);
                        }
                        _ => {}
                    }
                    true
                }
                (true, CLOSE) => {
                    host.closing = true;
                    host.stop();
                    v.end_fade();
                    true
                }
                (true, RESIZE) => {
                    v.end_fade();
                    v.layout(&host.ui);
                    true
                }
                (true, MOVED) => {
                    v.end_fade();
                    true
                }
                (true, SETTLE) => {
                    v.settle();
                    true
                }
                (true, RESET_DIVIDER) => {
                    let d = match msg.wParam {
                        0 => Divider::Columns,
                        1 => Divider::LeftRow,
                        _ => Divider::RightRow,
                    };
                    v.reset_divider(d);
                    true
                }
                (true, WAKE) => {
                    WAKE_PENDING.store(false, Ordering::Release);
                    true
                }
                (true, WORKER_WAKE) => {
                    if let Some(n) = &host.notifier {
                        n.clear();
                    }
                    host.poll();
                    *last_poll = Instant::now();
                    true
                }
                (true, SETTINGS) => {
                    if !v.manual {
                        let dark = system_dark();
                        if dark != v.dark {
                            v.end_fade();
                            v.dark = dark;
                            v.apply_theme();
                        }
                    }
                    v.motion = system_motion();
                    if !v.motion {
                        v.end_fade();
                        v.sync_caption_colors(if v.dark { 1.0 } else { 0.0 });
                    }
                    v.layout(&host.ui);
                    RedrawWindow(
                        hwnd,
                        null(),
                        null_mut(),
                        RDW_INVALIDATE | RDW_ERASE | RDW_FRAME | RDW_ALLCHILDREN | RDW_UPDATENOW,
                    );
                    true
                }
                (true, WM_TIMER) if msg.wParam == 2 => {
                    if SCENE.with_borrow(|slot| slot.as_ref().is_some_and(|s| s.drag.is_some())) {
                        SetTimer(hwnd, 2, 140, None);
                        false
                    } else {
                        KillTimer(hwnd, 2);
                        let mut need_font_snap = false;
                        let mut scaled_to = None;
                        let board = SCENE.with_borrow_mut(|slot| {
                            let s = slot.as_mut()?;
                            need_font_snap = (s.font_scale - s.layout.scale).abs() > 1e-4;
                            if (v.last_scale - s.layout.scale).abs() > 1e-4 {
                                scaled_to = Some(s.layout.scale);
                            }
                            let was_fast = s.fast_resize;
                            s.fast_resize = false;
                            was_fast.then(|| s.layout.diagram_pixels())
                        });
                        if need_font_snap {
                            v.layout(&host.ui);
                            RedrawWindow(hwnd, null(), null_mut(), RDW_UPDATENOW | RDW_ALLCHILDREN);
                        } else {
                            if let Some(scale) = scaled_to {
                                let list = v.child(Ledger);
                                let (top, tail) = log_position(list);
                                v.last_scale = scale;
                                v.log_metrics();
                                restore_log_position(list, top, tail);
                            }
                            if let Some(board) = board {
                                InvalidateRect(hwnd, &board, 0);
                                RedrawWindow(hwnd, &board, null_mut(), RDW_UPDATENOW);
                            }
                        }
                        false
                    }
                }
                (true, WM_TIMER) => {
                    if last_poll.elapsed() >= Duration::from_millis(80) {
                        host.poll();
                        *last_poll = Instant::now();
                    }
                    true
                }
                _ => {
                    if IsDialogMessageW(hwnd, msg) == 0 {
                        TranslateMessage(msg);
                        DispatchMessageW(msg);
                    }
                    false
                }
            }
        };
        let mut pacing = FramePacing::from_hz(monitor_refresh_hz(hwnd));
        let mut hires = HiResTimer(false);
        let mut dwm_ok = true;
        loop {
            if animating != AnimateMode::Idle {
                let mut quit = false;
                while PeekMessageW(&mut msg, null_mut(), 0, 0, PM_REMOVE) != 0 {
                    if msg.message == WM_QUIT {
                        quit = true;
                        break;
                    }
                    if msg.hwnd == hwnd && matches!(msg.message, RESIZE | MOVED | SETTINGS) {
                        pacing = FramePacing::from_hz(monitor_refresh_hz(hwnd));
                        dwm_ok = true;
                    }
                    handle_msg(&msg, &mut v, &mut host, &mut last_poll);
                }
                if quit || (host.closing && host.session.is_none()) {
                    break;
                }
                let frame_start = Instant::now();
                if last_poll.elapsed() >= Duration::from_millis(80) {
                    host.poll();
                    last_poll = frame_start;
                }
                if host.closing && host.session.is_none() {
                    break;
                }
                let (next_anim, any_dirty) = v.sync(&host.ui);
                animating = next_anim;
                if any_dirty && IsIconic(hwnd) == 0 {
                    // Present dirty regions synchronously on this VSync tick so WM_MOUSEMOVE
                    // cannot starve WM_PAINT or push presentation a frame late.
                    RedrawWindow(hwnd, null(), null_mut(), RDW_UPDATENOW | RDW_ALLCHILDREN);
                }
                if animating == AnimateMode::Idle {
                    hires.set(false);
                    continue;
                }

                let dragging =
                    SCENE.with_borrow(|s| s.as_ref().is_some_and(|sc| sc.drag.is_some()));
                let (target_dur, stride) = if animating == AnimateMode::Active {
                    (pacing.active_target, pacing.active_vblanks)
                } else {
                    (pacing.pulse_target, pacing.pulse_vblanks)
                };
                let deadline = frame_start + target_dur;
                let slack = pacing.vblank / 3;

                if dwm_ok && !dragging && IsWindowVisible(hwnd) != 0 && IsIconic(hwnd) == 0 {
                    hires.set(false);
                    let mut flushes = 0u32;
                    while flushes < stride && Instant::now() + slack < deadline {
                        if DwmFlush() != 0 {
                            dwm_ok = false;
                            break;
                        }
                        flushes += 1;
                        let mut woke = false;
                        while PeekMessageW(&mut msg, null_mut(), 0, 0, PM_REMOVE) != 0 {
                            if msg.message == WM_QUIT {
                                quit = true;
                                break;
                            }
                            if msg.hwnd == hwnd && matches!(msg.message, RESIZE | MOVED | SETTINGS)
                            {
                                pacing = FramePacing::from_hz(monitor_refresh_hz(hwnd));
                            }
                            if handle_msg(&msg, &mut v, &mut host, &mut last_poll) {
                                woke = true;
                            }
                        }
                        if quit || (host.closing && host.session.is_none()) {
                            break;
                        }
                        if woke && animating == AnimateMode::Pulse {
                            break;
                        }
                    }
                    if quit || (host.closing && host.session.is_none()) {
                        break;
                    }
                    if dwm_ok && flushes >= stride && Instant::now() + target_dur / 2 < deadline {
                        dwm_ok = false;
                    }
                }

                if !dwm_ok || dragging {
                    hires.set(animating == AnimateMode::Active);
                    let now = Instant::now();
                    if now < deadline {
                        let rem = deadline - now;
                        if rem >= Duration::from_millis(1) {
                            MsgWaitForMultipleObjectsEx(
                                0,
                                null(),
                                rem.as_millis() as u32,
                                QS_ALLINPUT,
                                MWMO_INPUTAVAILABLE,
                            );
                        }
                    }
                }
            } else {
                hires.set(false);
                // Minimization cancels the resize timer. Keep the pending font update,
                // but release scratch surfaces until the window is visible again.
                if IsIconic(hwnd) != 0 || !SCENE.with_borrow(|s| s.as_ref().is_some_and(|s| s.fast_resize)) {
                    painting::idle();
                }
                let got = GetMessageW(&mut msg, null_mut(), 0, 0);
                if got < 0 {
                    return Err(io::Error::last_os_error().into());
                }
                if got == 0 {
                    break;
                }
                if msg.hwnd == hwnd && matches!(msg.message, RESIZE | MOVED | SETTINGS) {
                    pacing = FramePacing::from_hz(monitor_refresh_hz(hwnd));
                    dwm_ok = true;
                }
                let need_sync = handle_msg(&msg, &mut v, &mut host, &mut last_poll);
                if host.closing && host.session.is_none() {
                    break;
                }
                if need_sync {
                    let (next_anim, any_dirty) = v.sync(&host.ui);
                    animating = next_anim;
                    if any_dirty && IsIconic(hwnd) == 0 {
                        RedrawWindow(hwnd, null(), null_mut(), RDW_UPDATENOW | RDW_ALLCHILDREN);
                    }
                    if msg.hwnd == hwnd
                        && msg.message == ACTION
                        && matches!(Id::from_raw(msg.wParam), Some(Primary | Check))
                    {
                        last_poll = Instant::now();
                    }
                }
            }
        }
        v.save_prefs();
        Ok(())
    }
}
pub fn startup_error(s: &str) {
    unsafe {
        MessageBoxW(null_mut(), wide(s).as_ptr(), w!("JumpBot"), MB_ICONERROR);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ui_prefs_sanitizes_corrupt_values() {
        let dirty = UiPrefs {
            dark: Some(true),
            manual_theme: true,
            ratios: [f32::NAN, 0.01, 0.99],
            log_size: 42,
            width: 300,
            height: 9999,
        }
        .sanitized();
        assert_eq!(dirty.log_size, 20);
        assert_eq!(dirty.width, 700);
        assert_eq!(dirty.height, 2160);
        assert!(dirty.ratios[0].is_finite() && dirty.ratios[0] >= 0.15);
        assert_eq!(dirty.ratios[1], 0.15);
        assert_eq!(dirty.ratios[2], 0.85);
    }

    #[test]
    fn sync_scene_stage_fields_gates_combo_pulse_alert_and_telemetry() {
        use serde_json::json;

        let mut c = Console::new(None);
        c.status = json!({
            "streak": 4,
            "state": "playing",
            "last_hold_ms": 540.0,
            "k": 2.61,
            "window": {"title": "跳一跳"}
        });
        let idle = sync_scene_stage_fields(&c, true);
        assert_eq!(idle.conn_state, ConnState::Disconnected);
        assert_eq!(idle.combo_streak, 0);
        assert_eq!(idle.footer_telemetry, "");
        assert!(!idle.conn_pulse_active);
        assert!(!idle.stage_alert);

        c.started(false);
        c.update(json!({
            "state": "waiting_window",
            "window": null
        }));
        let waiting = sync_scene_stage_fields(&c, true);
        assert_eq!(waiting.conn_state, ConnState::Waiting);
        assert!(waiting.conn_pulse_active);
        assert!(!waiting.stage_alert);

        let waiting_rm = sync_scene_stage_fields(&c, false);
        assert_eq!(waiting_rm.conn_state, ConnState::Waiting);
        assert!(!waiting_rm.conn_pulse_active);

        c.update(json!({
            "streak": 3,
            "state": "playing",
            "last_hold_ms": 540.0,
            "k": 2.61,
            "window": {"title": "跳一跳"}
        }));
        let live = sync_scene_stage_fields(&c, true);
        assert_eq!(live.conn_state, ConnState::Connected);
        assert_eq!(live.combo_streak, 3);
        assert!(live.conn_pulse_active);
        assert!(!live.stage_alert);
        assert!(live.footer_telemetry.contains("540 ms"));
        assert!(live.footer_telemetry.contains("×3"));

        let live_rm = sync_scene_stage_fields(&c, false);
        assert_eq!(live_rm.combo_streak, 3);
        assert!(!live_rm.conn_pulse_active);

        c.update(json!({"state": "capture_blocked"}));
        let alert = sync_scene_stage_fields(&c, true);
        assert_eq!(alert.conn_state, ConnState::Waiting);
        assert!(alert.stage_alert);
        assert!(alert.conn_pulse_active);

        c.update(json!({"state": "paused"}));
        let paused = sync_scene_stage_fields(&c, true);
        assert_eq!(paused.conn_state, ConnState::Disconnected);
        assert!(!paused.conn_pulse_active);
        assert!(!paused.stage_alert);

        c.exited(false, false, Some(2), Some("boom"));
        let stopped_alert = sync_scene_stage_fields(&c, true);
        assert_eq!(stopped_alert.combo_streak, 0);
        assert_eq!(stopped_alert.footer_telemetry, "");
        assert!(!stopped_alert.conn_pulse_active);
        assert!(stopped_alert.stage_alert);
    }

    #[test]
    fn stale_combo_clears_on_unknown_landing_or_window_restart() {
        use serde_json::json;
        for (transition, phase) in [
            (json!({"state":"playing","jump_uid":"3","last_result":"unknown","hits":2,"streak":0}), "paused"),
            (json!({"state":"starting","run_uid":"next","jumps":0,"streak":0}), "waiting_window"),
        ] {
            let mut c = Console::new(None);
            c.started(false);
            c.update(json!({"state":"playing","jump_uid":"2","last_result":"landed",
                "hits":2,"streak":2,"last_hold_ms":420}));
            assert_eq!(sync_scene_stage_fields(&c, true).combo_streak, 2);
            c.update(transition);
            assert_eq!(sync_scene_stage_fields(&c, true).combo_streak, 0);
            c.update(json!({"state":phase,"last_hold_ms":420,"streak":0}));
            let scene = sync_scene_stage_fields(&c, true);
            assert_eq!(scene.combo_streak, 0);
            assert!(!scene.footer_telemetry.contains("连击"));
        }
    }

    #[test]
    fn frame_pacing_selects_exact_vsync_divisors() {
        let p60 = FramePacing::from_hz(60);
        assert_eq!((p60.active_vblanks, p60.pulse_vblanks), (1, 1));
        let p120 = FramePacing::from_hz(120);
        assert_eq!((p120.active_vblanks, p120.pulse_vblanks), (1, 2));
        let p144 = FramePacing::from_hz(144);
        assert_eq!((p144.active_vblanks, p144.pulse_vblanks), (1, 2));
        let p165 = FramePacing::from_hz(165);
        assert_eq!((p165.active_vblanks, p165.pulse_vblanks), (2, 3));
        let p240 = FramePacing::from_hz(240);
        assert_eq!((p240.active_vblanks, p240.pulse_vblanks), (2, 4));
        assert!((p240.active_target.as_secs_f64() - 1.0 / 120.0).abs() < 1e-4);
        assert!((p240.pulse_target.as_secs_f64() - 1.0 / 60.0).abs() < 1e-4);
        let p360 = FramePacing::from_hz(360);
        assert_eq!((p360.active_vblanks, p360.pulse_vblanks), (3, 6));
    }

    #[test]
    fn qpc_clock_clamps_dt_and_resets_after_idle() {
        let mut clock = QpcClock::new();
        // First tick out of idle must return minimal step (no stale jump).
        let first = clock.tick(1.0 / 60.0);
        assert!((first - 1e-4).abs() < 1e-6, "first={first}");
        let second = clock.tick(1.0 / 60.0);
        assert!(
            second.is_finite() && (1e-4..=1.0 / 30.0).contains(&second),
            "second={second}"
        );
        clock.mark_idle();
        std::thread::sleep(Duration::from_millis(15));
        let wake = clock.tick(1.0 / 60.0);
        assert!((wake - 1e-4).abs() < 1e-6, "wake={wake}");
    }

    #[test]
    fn reveal_band_produces_valid_premultiplied_bgra_wavefront() {
        let w = 160;
        let h = 120;
        let src_px: u32 = 0xFF_E8_F1_F5; // opaque warm light pixel (A=255, R=0xE8, G=0xF1, B=0xF5)
        let src = vec![src_px; (w * h) as usize];
        let mut dst = src.clone();

        render_reveal_band(&mut dst, &src, w, h, 80, 60, -28.0, 48.0, 16.0, 12.0, 0.85);

        // Center (dist = 0 << 48 - 16) must be completely transparent.
        assert_eq!(dst[(60 * w + 80) as usize], 0);
        // Far corner (dist ~ 100 >> 48 + 16) must remain exact opaque source pixel.
        assert_eq!(dst[0], src_px);
        // Wavefront pixel at dist = 48 must carry non-zero luminous amber premultiplied glow.
        let wave_px = dst[(60 * w + 128) as usize];
        let wa = (wave_px >> 24) & 0xff;
        let wr = (wave_px >> 16) & 0xff;
        let wg = (wave_px >> 8) & 0xff;
        let wb = wave_px & 0xff;
        assert!(
            wa > 0 && wr >= wg && wg > wb,
            "wavefront should glow warm amber: {wave_px:#010x}"
        );
        // Every pixel must satisfy premultiplied BGRA invariants (r, g, b <= a).
        for &px in &dst {
            let a = (px >> 24) & 0xff;
            let r = (px >> 16) & 0xff;
            let g = (px >> 8) & 0xff;
            let b = px & 0xff;
            assert!(r <= a && g <= a && b <= a, "invalid premultiplied pixel: {px:#010x}");
        }

        // Incremental multi-frame expansion must match a single full-frame pass bit-for-bit.
        let mut inc = src.clone();
        let mut prev_r = -28.0_f32;
        for step in 1..=12 {
            let next_r = -28.0 + step as f32 * 14.0;
            render_reveal_band(&mut inc, &src, w, h, 80, 60, prev_r, next_r, 16.0, 12.0, 0.72);
            prev_r = next_r;
        }
        let mut full = src.clone();
        render_reveal_band(&mut full, &src, w, h, 80, 60, -28.0, prev_r, 16.0, 12.0, 0.72);
        assert_eq!(inc, full, "incremental annulus reveal must match full pass bit-for-bit");
    }

    #[test]
    fn fade_overlay_blocks_show_when_surface_is_dismissed() {
        unsafe {
            dismiss_fade_surface();
            let instance = GetModuleHandleW(null());
            let fade_wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                lpfnWndProc: Some(fade_wndproc),
                hInstance: instance,
                lpszClassName: w!("JumpBotFade"),
                ..Default::default()
            };
            let _ = RegisterClassExW(&fade_wc);
            let overlay = CreateWindowExW(
                WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
                w!("JumpBotFade"),
                w!(""),
                WS_POPUP,
                0,
                0,
                64,
                64,
                null_mut(),
                null_mut(),
                instance,
                null(),
            );
            assert!(!overlay.is_null(), "create fade overlay failed");

            let mut pos = WINDOWPOS {
                hwnd: overlay,
                flags: SWP_SHOWWINDOW | SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE,
                ..Default::default()
            };
            let _ = SendMessageW(
                overlay,
                WM_WINDOWPOSCHANGING,
                0,
                (&mut pos as *mut WINDOWPOS) as isize,
            );
            assert_eq!(pos.flags & SWP_SHOWWINDOW, 0, "SWP_SHOWWINDOW must be cleared");
            assert_ne!(pos.flags & SWP_HIDEWINDOW, 0, "SWP_HIDEWINDOW must be set");

            ShowWindow(overlay, SW_SHOWNOACTIVATE);
            assert_eq!(
                IsWindowVisible(overlay),
                0,
                "overlay must remain hidden when FADE_SURFACE is None"
            );

            // Simulate parent restore sending SW_PARENTOPENING to an owned popup.
            SendMessageW(overlay, WM_SHOWWINDOW, 1, SW_PARENTOPENING as isize);
            assert_eq!(
                IsWindowVisible(overlay),
                0,
                "SW_PARENTOPENING must not resurrect dismissed fade overlay"
            );

            DestroyWindow(overlay);
        }
    }

    #[test]
    fn capture_visual_snapshots() {
        use crate::console::Jump;
        use serde_json::json;

        let Ok(dir) = std::env::var("JUMPBOT_SHOT_DIR") else {
            return;
        };
        let out_dir = PathBuf::from(dir);
        fs::create_dir_all(&out_dir).expect("create JUMPBOT_SHOT_DIR");

        unsafe {
            SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
            let com_inited = CoInitializeEx(None, COINIT_APARTMENTTHREADED).is_ok();
            struct TestCom(bool);
            impl Drop for TestCom {
                fn drop(&mut self) {
                    if self.0 {
                        unsafe { CoUninitialize() }
                    }
                }
            }
            let _com = TestCom(com_inited);

            let instance = GetModuleHandleW(null());
            let class = w!("JumpBotConsole");
            let wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: CS_DBLCLKS,
                hIcon: LoadIconW(null_mut(), IDI_APPLICATION),
                lpfnWndProc: Some(wndproc),
                hInstance: instance,
                lpszClassName: class,
                hCursor: LoadCursorW(null_mut(), IDC_ARROW),
                ..Default::default()
            };
            let _ = RegisterClassExW(&wc);
            let fade_wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                lpfnWndProc: Some(fade_wndproc),
                hInstance: instance,
                lpszClassName: w!("JumpBotFade"),
                ..Default::default()
            };
            let _ = RegisterClassExW(&fade_wc);

            let sys_dpi = GetDpiForSystem().max(96) as i32;
            let hwnd = CreateWindowExW(
                WS_EX_CONTROLPARENT,
                class,
                w!("跳一跳控制台 / JumpBot"),
                WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN,
                40,
                40,
                1200 * sys_dpi / 96,
                830 * sys_dpi / 96,
                null_mut(),
                null_mut(),
                instance,
                null(),
            );
            assert!(!hwnd.is_null(), "CreateWindowExW failed");

            let cloak = 1i32;
            let _ = DwmSetWindowAttribute(hwnd, 13, (&cloak as *const i32).cast(), 4);
            ShowWindow(hwnd, SW_SHOWNOACTIVATE);

            let prefs = UiPrefs {
                dark: Some(true),
                manual_theme: true,
                ..UiPrefs::default()
            };
            let mut v = View::new(hwnd, &prefs).expect("View::new");
            v.motion = true;

            let capture_png = |hwnd: HWND, name: &str, composite_fade: bool| {
                RedrawWindow(
                    hwnd,
                    null(),
                    null_mut(),
                    RDW_INVALIDATE | RDW_ERASE | RDW_FRAME | RDW_ALLCHILDREN | RDW_UPDATENOW,
                );
                let mut r = RECT::default();
                GetClientRect(hwnd, &mut r);
                let w = r.right.max(1);
                let h = r.bottom.max(1);
                let win_dc = GetDC(hwnd);
                let mem_dc = CreateCompatibleDC(win_dc);
                let bmi = BITMAPINFO {
                    bmiHeader: BITMAPINFOHEADER {
                        biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                        biWidth: w,
                        biHeight: -h,
                        biPlanes: 1,
                        biBitCount: 32,
                        biCompression: BI_RGB,
                        ..Default::default()
                    },
                    ..Default::default()
                };
                let mut bits_raw: *mut std::ffi::c_void = null_mut();
                let bmp = CreateDIBSection(
                    mem_dc,
                    &bmi,
                    DIB_RGB_COLORS,
                    &mut bits_raw,
                    null_mut(),
                    0,
                );
                ReleaseDC(hwnd, win_dc);
                assert!(!mem_dc.is_null() && !bmp.is_null() && !bits_raw.is_null());
                let old = SelectObject(mem_dc, bmp);
                let ok = PrintWindow(hwnd, mem_dc, 3);
                assert_ne!(ok, 0, "PrintWindow failed for {name}");
                GdiFlush();

                let count = (w as usize) * (h as usize);
                let bg_slice = std::slice::from_raw_parts(bits_raw as *const u32, count);
                let mut rgb = vec![0u8; count * 3];
                for (i, &px) in bg_slice.iter().enumerate() {
                    rgb[i * 3] = ((px >> 16) & 0xff) as u8;
                    rgb[i * 3 + 1] = ((px >> 8) & 0xff) as u8;
                    rgb[i * 3 + 2] = (px & 0xff) as u8;
                }
                if composite_fade {
                    FADE_SURFACE.with_borrow(|slot| {
                        if let Some(surf) = slot.as_ref() {
                            if surf.w == w && surf.h == h && !surf.bits.is_null() {
                                let fg = std::slice::from_raw_parts(surf.bits, count);
                                for (i, &fpx) in fg.iter().enumerate() {
                                    let fa = (fpx >> 24) & 0xff;
                                    if fa == 0 {
                                        continue;
                                    }
                                    let fr = (fpx >> 16) & 0xff;
                                    let fg_c = (fpx >> 8) & 0xff;
                                    let fb = fpx & 0xff;
                                    let inv_a = 255 - fa;
                                    let br = rgb[i * 3] as u32;
                                    let bg_c = rgb[i * 3 + 1] as u32;
                                    let bb = rgb[i * 3 + 2] as u32;
                                    rgb[i * 3] = (fr + (br * inv_a + 127) / 255).min(255) as u8;
                                    rgb[i * 3 + 1] =
                                        (fg_c + (bg_c * inv_a + 127) / 255).min(255) as u8;
                                    rgb[i * 3 + 2] =
                                        (fb + (bb * inv_a + 127) / 255).min(255) as u8;
                                }
                            }
                        }
                    });
                }
                SelectObject(mem_dc, old);
                DeleteObject(bmp);
                DeleteDC(mem_dc);

                let img = image::RgbImage::from_raw(w as u32, h as u32, rgb)
                    .expect("RgbImage dimensions");
                img.save(out_dir.join(format!("{name}.png")))
                    .expect("save snapshot png");
            };

            let settle_view = |v: &mut View, ui: &Console, now: Instant, steps: usize| {
                v.transition = now - Duration::from_secs(2);
                SCENE.with_borrow_mut(|slot| {
                    if let Some(s) = slot {
                        s.transition = v.transition;
                        s.fast_resize = false;
                    }
                });
                for _ in 0..steps {
                    v.sync_step(ui, 1.0 / 60.0, now);
                }
                // Age log entry timestamps so all rows render at crisp full opacity.
                SCENE.with_borrow_mut(|slot| {
                    if let Some(s) = slot {
                        let old_ts = now - Duration::from_secs(2);
                        for item in &mut s.log_items {
                            item.1 = old_ts;
                        }
                    }
                });
            };

            let set_theme = |v: &mut View, ui: &Console, dark: bool, now: Instant| {
                v.end_fade();
                v.dark = dark;
                v.apply_theme();
                v.transition = now - Duration::from_secs(2);
                v.layout(ui);
                let target = if dark { 1.0 } else { 0.0 };
                SCENE.with_borrow_mut(|slot| {
                    if let Some(s) = slot {
                        s.theme_thumb.snap(target);
                        s.transition = v.transition;
                    }
                });
                settle_view(v, ui, now, 60);
            };

            let resize_to = |hwnd: HWND, v: &mut View, ui: &Console, w: i32, h: i32, now: Instant| {
                let dpi = GetDpiForWindow(hwnd).max(96) as i32;
                SetWindowPos(
                    hwnd,
                    null_mut(),
                    40,
                    40,
                    w * dpi / 96,
                    h * dpi / 96,
                    SWP_NOZORDER | SWP_NOACTIVATE,
                );
                KillTimer(hwnd, 2);
                SCENE.with_borrow_mut(|slot| {
                    if let Some(s) = slot {
                        s.fast_resize = false;
                    }
                });
                v.layout(ui);
                settle_view(v, ui, now, 45);
            };

            let mut next_epoch = 1u64;
            let mut make_live =
                |now: Instant, score: i64, jumps: i64, combo: u32, hold_ms: f64| {
                    let mut c = Console::new(None);
                    c.started(false);
                    next_epoch += 1;
                    c.log_epoch = next_epoch;
                c.log("已启动 · 后端：自动选择 · 窗口重开后继续".into());
                c.log("已找到游戏窗口，准备开始。 窗口 0x001A08C2，进程 18420".into());
                c.log("本轮实际识别后端：cuda".into());
                c.log("第 12 跳　已落地　分数 24　蓄力 438 ms".into());
                c.log("第 13 跳　已落地　分数 26　蓄力 482 ms".into());
                c.log(format!(
                    "第 {jumps} 跳　已落地　分数 {score}　蓄力 {hold_ms:.0} ms"
                ));
                c.phase = "playing".into();
                c.observed = now;
                c.status = json!({
                    "state": "playing",
                    "game_state": "playing",
                    "hotkey_registered": true,
                    "control_generation": 1,
                    "pause_hotkey": "Alt+P",
                    "mask_backend": "cuda",
                    "background_kernel": "rust",
                    "score": score,
                    "streak": combo,
                    "jumps": jumps,
                    "hit_rate": 92.8,
                    "landing_rate": 96.4,
                    "active_elapsed_s": 124.0,
                    "elapsed_running": true,
                    "last_hold_ms": hold_ms,
                    "last_dist_px": 238.0,
                    "k": 2.58,
                    "window": {
                        "title": "跳一跳",
                        "pid": 18420,
                        "hwnd": 1706178,
                        "client": [50, 30, 596, 1072]
                    }
                });
                c
            };

            let now = Instant::now();
            let idle = Console::new(None);

            // 01_dark_idle
            set_theme(&mut v, &idle, true, now);
            capture_png(hwnd, "01_dark_idle", false);

            // 02_light_idle
            set_theme(&mut v, &idle, false, now);
            capture_png(hwnd, "02_light_idle", false);

            // 03_theme_mid_reveal (Light -> Dark circular feathered wavefront + amber ring)
            RedrawWindow(
                hwnd,
                null(),
                null_mut(),
                RDW_INVALIDATE | RDW_ERASE | RDW_FRAME | RDW_ALLCHILDREN | RDW_UPDATENOW,
            );
            v.start_fade();
            if !v.fade_overlay.is_null() {
                ShowWindow(v.fade_overlay, SW_HIDE);
            }
            v.dark = true;
            v.apply_theme();
            v.transition = now - Duration::from_secs(2);
            v.layout(&idle);
            let mut held_fade = v.fade.take();
            for _ in 0..10 {
                v.sync_step(&idle, 1.0 / 60.0, now);
            }
            if let Some(fade) = held_fade.as_mut() {
                let _ = fade.step(0.16, false);
            }
            v.fade = held_fade;
            capture_png(hwnd, "03_theme_mid_reveal", true);
            v.end_fade();

            // 04_dark_hover_primary
            set_theme(&mut v, &idle, true, now);
            SCENE.with_borrow_mut(|slot| {
                if let Some(s) = slot {
                    let anim = s.buttons.entry(Primary).or_default();
                    anim.hover.snap(1.0);
                    anim.cursor_u = 0.36;
                }
            });
            InvalidateRect(v.child(Primary), null(), 0);
            capture_png(hwnd, "04_dark_hover_primary", false);
            SCENE.with_borrow_mut(|slot| {
                if let Some(s) = slot {
                    let anim = s.buttons.entry(Primary).or_default();
                    anim.hover.snap(0.0);
                    anim.cursor_u = 0.5;
                }
            });

            // 05_dark_live_charging
            let charging_ui = make_live(now, 28, 14, 0, 465.0);
            set_theme(&mut v, &charging_ui, true, now);
            SCENE.with_borrow_mut(|slot| {
                if let Some(s) = slot {
                    s.charging.snap(1.0);
                    s.charge_started = Some(now - Duration::from_millis(520));
                    s.hit_gauge.snap(0.928);
                    s.land_gauge.snap(0.964);
                }
            });
            capture_png(hwnd, "05_dark_live_charging", false);

            // 06_dark_midflight
            let mut midflight_ui = make_live(now, 30, 15, 0, 490.0);
            midflight_ui.phase = "landing".into();
            midflight_ui.status["state"] = json!("landing");
            midflight_ui.landed = Some(Jump::next(None, now - Duration::from_millis(165)));
            settle_view(&mut v, &midflight_ui, now, 12);
            SCENE.with_borrow_mut(|slot| {
                if let Some(s) = slot {
                    s.charging.snap(0.0);
                    s.stage_spot.snap(0.49, 0.64);
                    for rl in s.rollers.values_mut() {
                        rl.snap();
                    }
                    s.frame_time = now;
                }
            });
            capture_png(hwnd, "06_dark_midflight", false);

            // 07_dark_bullseye_combo
            let mut combo_ui = make_live(now, 42, 18, 4, 510.0);
            combo_ui.status["hit_rate"] = json!(94.4);
            combo_ui.status["landing_rate"] = json!(100.0);
            let jump_start = now - Jump::FLIGHT_DURATION - Duration::from_millis(75);
            let mut bullseye_jump = Jump::next(None, jump_start).with_bullseye(true);
            bullseye_jump.combo = 4;
            bullseye_jump.score_delta = 8;
            combo_ui.landed = Some(bullseye_jump);
            settle_view(&mut v, &combo_ui, now, 30);
            SCENE.with_borrow_mut(|slot| {
                if let Some(s) = slot {
                    s.charging.snap(0.0);
                    s.combo_badge.snap(1.05);
                    s.stage_spot.snap(0.68, 0.58);
                    s.hit_gauge.snap(0.944);
                    s.land_gauge.snap(1.0);
                    s.frame_time = now;
                }
            });
            capture_png(hwnd, "07_dark_bullseye_combo", false);

            // 08_light_bullseye_combo
            set_theme(&mut v, &combo_ui, false, now);
            SCENE.with_borrow_mut(|slot| {
                if let Some(s) = slot {
                    s.charging.snap(0.0);
                    s.combo_badge.snap(1.05);
                    s.stage_spot.snap(0.68, 0.58);
                    s.hit_gauge.snap(0.944);
                    s.land_gauge.snap(1.0);
                    s.frame_time = now;
                }
            });
            capture_png(hwnd, "08_light_bullseye_combo", false);

            // 09_dark_alert_blocked
            let mut blocked_ui = make_live(now, 42, 18, 0, 510.0);
            blocked_ui.phase = "capture_blocked".into();
            blocked_ui.status["state"] = json!("capture_blocked");
            blocked_ui.status["stop_reason"] = json!("游戏窗口被遮挡，请确保完整可见。");
            blocked_ui.status["window"] = serde_json::Value::Null;
            blocked_ui.log("无法读取画面：游戏窗口被遮挡，请确保完整可见。".into());
            set_theme(&mut v, &blocked_ui, true, now);
            capture_png(hwnd, "09_dark_alert_blocked", false);

            // 10_dark_notice_success
            let mut notice_ok = Console::new(None);
            notice_ok.log_epoch = 100;
            notice_ok.notice = "CPU 无输入自检通过。".into();
            notice_ok.log("CPU 无输入自检通过，识别管线正常。".into());
            set_theme(&mut v, &notice_ok, true, now);
            capture_png(hwnd, "10_dark_notice_success", false);

            // 11_dark_notice_alert
            let mut notice_alert = Console::new(None);
            notice_alert.log_epoch = 101;
            notice_alert.phase = "stopped".into();
            notice_alert.notice = "暂停快捷键无法注册。请停止脚本，释放快捷键后再启动。".into();
            notice_alert.log(notice_alert.notice.clone());
            set_theme(&mut v, &notice_alert, true, now);
            capture_png(hwnd, "11_dark_notice_alert", false);

            // 12_light_notice_success
            set_theme(&mut v, &notice_ok, false, now);
            capture_png(hwnd, "12_light_notice_success", false);

            // 13_compact_720x560_dark
            let compact_ui = make_live(now, 42, 18, 2, 480.0);
            set_theme(&mut v, &compact_ui, true, now);
            resize_to(hwnd, &mut v, &compact_ui, 720, 560, now);
            capture_png(hwnd, "13_compact_720x560_dark", false);

            // 14_wide_1440x860_light
            set_theme(&mut v, &combo_ui, false, now);
            resize_to(hwnd, &mut v, &combo_ui, 1440, 860, now);
            SCENE.with_borrow_mut(|slot| {
                if let Some(s) = slot {
                    s.charging.snap(0.0);
                    s.combo_badge.snap(1.04);
                    s.stage_spot.snap(0.68, 0.58);
                    s.hit_gauge.snap(0.944);
                    s.land_gauge.snap(1.0);
                    s.frame_time = now;
                }
            });
            capture_png(hwnd, "14_wide_1440x860_light", false);

            drop(v);
        }
    }
}
