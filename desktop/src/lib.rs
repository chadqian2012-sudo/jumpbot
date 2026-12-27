mod calibration;
#[allow(dead_code, clippy::too_many_arguments)]
mod closed_loop;
mod control;
#[allow(dead_code)]
mod diag_bundle;
pub mod diagnostics;
mod harvest;
mod landing;
mod masks;
mod options;
#[allow(dead_code)]
mod platform;
mod play;
pub mod profile;
#[allow(dead_code)]
mod records;
mod regions;
#[allow(dead_code)]
mod residual_mlp;
pub mod runtime;
mod screen;
mod skin;
#[allow(clippy::type_complexity, clippy::implicit_saturating_sub)]
mod special_blocks;
mod template;
mod vision;

use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
};
pub type Result<T> = std::result::Result<T, String>;

// A one-pixel window change should not double the image buffers.
fn resize_plane<T: Copy>(plane: &mut Vec<T>, n: usize, value: T) {
    if n > plane.capacity() {
        plane.reserve_exact(n - plane.len() + plane.len() / 64);
    }
    plane.resize(n, value);
}

#[derive(Clone, Default)]
pub struct Frame {
    pub width: usize,
    pub height: usize,
    pub bgr: Vec<u8>,
}
impl Frame {
    pub(crate) fn is_solid_color(&self) -> bool {
        let pixels = self.bgr.as_chunks::<3>().0;
        pixels.len() < 2 || pixels[1..] == pixels[..pixels.len() - 1]
    }

    pub fn valid(&self) -> bool {
        self.width > 0
            && self.height > 0
            && self.width <= i32::MAX as usize
            && self.height <= i32::MAX as usize
            && self
                .width
                .checked_mul(self.height)
                .and_then(|n| n.checked_mul(3))
                == Some(self.bgr.len())
    }
}

pub fn asset_dir() -> PathBuf {
    let exe = std::env::current_exe().expect("Windows executable path");
    let dir = exe.parent().unwrap();
    // Cargo can run tests outside the checkout when CARGO_TARGET_DIR is set.
    let manifest = std::env::var_os("CARGO_MANIFEST_DIR");
    dir.ancestors()
        .chain(manifest.iter().flat_map(|p| Path::new(p).ancestors()))
        .find(|&p| {
            (p == dir || p.join("desktop/Cargo.toml").is_file()) && p.join("templates").is_dir()
        })
        .unwrap_or(dir)
        .to_path_buf()
}

#[derive(Clone)]
pub struct Config(pub Value);
impl Default for Config {
    fn default() -> Self {
        Self(serde_json::from_str(include_str!("../../config.json")).expect("bundled config"))
    }
}
impl Config {
    pub fn load(path: &Path) -> Result<Self> {
        let mut cfg = Self::default();
        let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let user: Value =
            serde_json::from_str(text.trim_start_matches('\u{feff}')).map_err(|e| e.to_string())?;
        for (k, v) in user.as_object().ok_or("config.json 需要一个对象")? {
            let Some(slot) = cfg.0.get_mut(k) else {
                eprintln!("忽略未知配置项 {k}");
                continue;
            };
            Self::assign(k, slot, v.clone())?;
        }
        cfg.validate()?;
        Ok(cfg)
    }
    fn assign(key: &str, slot: &mut Value, value: Value) -> Result<()> {
        let valid = match slot {
            Value::Array(a) => value.as_array().is_some_and(|b| {
                b.len() == a.len()
                    && b.iter()
                        .all(|x| x.as_f64().is_some_and(|n| (0.0..=1.0).contains(&n)))
            }),
            _ => std::mem::discriminant(slot) == std::mem::discriminant(&value),
        };
        if !valid {
            return Err(format!("配置项 {key} 类型或范围不正确"));
        }
        *slot = value;
        Ok(())
    }
    pub fn validate(&self) -> Result<()> {
        for key in ["window_title_pattern", "window_exe_hint"] {
            if self.s(key).trim().is_empty() {
                return Err(format!("{key} 不能为空，避免选错游戏窗口"));
            }
        }
        if (0..2).any(|i| self.at("press_point", i) >= 1.) {
            return Err("press_point 必须在窗口内，坐标应小于 1".into());
        }
        if (0..2).any(|i| self.at("score_roi", i) >= self.at("score_roi", i + 2)) {
            return Err("score_roi 的右界须大于左界，下界须大于上界".into());
        }
        let dim = |key: &str| {
            self.0[key]
                .as_u64()
                .filter(|n| *n > 0 && *n <= i32::MAX as u64)
        };
        let pixels = dim("window_ref_width")
            .zip(dim("window_ref_height"))
            .map(|(w, h)| w * h);
        if pixels.is_none_or(|n| n > 32 * 1024 * 1024)
            || self.0["window_size_tol_px"].as_u64().is_none()
        {
            return Err(
                "标定宽高必须为正整数，总像素不能超过 33554432，尺寸容差必须为非负整数".into(),
            );
        }
        if self.0["max_jumps"].as_u64().is_none()
            || self.f("press_duration_min_ms") <= 0.
            || self.f("press_duration_max_ms") < self.f("press_duration_min_ms")
            || self.i("detect_retry_limit") < 1
        {
            return Err("次数或按压区间无效".into());
        }
        for (lo, hi) in [
            ("min_k_ratio", "max_k_ratio"),
            ("piece_min_area_ratio", "piece_max_area_ratio"),
            ("min_jump_dist_ratio", "max_jump_dist_ratio"),
        ] {
            if self.f(lo) < 0. || self.f(lo) > self.f(hi) {
                return Err(format!("{lo} 超出 {hi}"));
            }
        }
        for key in [
            "max_step_ratio",
            "residual_trim_ratio",
            "k",
            "gamma",
            "restart_wait_s",
        ] {
            if self.f(key) < 0. {
                return Err(format!("{key} 必须非负"));
            }
        }
        let top_bar = self.f("top_bar_ratio");
        let bottom_bar = self.f("bottom_bar_ratio");
        if !(0.0..1.0).contains(&top_bar)
            || !(0.0..1.0).contains(&bottom_bar)
            || top_bar + bottom_bar >= 1.0
        {
            return Err("top_bar_ratio 与 bottom_bar_ratio 必须位于 [0, 1) 且之和小于 1".into());
        }
        for key in [
            "press_duration_max_ms",
            "score_reread_first_ms",
            "settle_poll_ms",
            "acquire_poll_ms",
            "start_delay_s",
            "startup_wait_s",
            "window_wait_s",
            "max_runtime_s",
            "settle_timeout_s",
        ] {
            if std::time::Duration::try_from_secs_f64(self.f(key)).is_err() {
                return Err(format!("{key} 须为非负数且在计时范围内"));
            }
        }
        Ok(())
    }
    pub fn f(&self, k: &str) -> f64 {
        self.0[k].as_f64().expect(k)
    }
    pub fn i(&self, k: &str) -> i64 {
        self.f(k) as i64
    }
    pub fn b(&self, k: &str) -> bool {
        self.0[k].as_bool().expect(k)
    }
    pub fn s(&self, k: &str) -> &str {
        self.0[k].as_str().expect(k)
    }
    pub fn at(&self, k: &str, n: usize) -> f64 {
        self.0[k][n].as_f64().expect(k)
    }
}

pub(crate) fn update_config<const N: usize>(
    path: &Path,
    updates: [(&str, Value); N],
) -> Result<()> {
    use std::io::Write;
    let mut config: Value = match fs::read_to_string(path) {
        Ok(text) => {
            serde_json::from_str(text.trim_start_matches('\u{feff}')).map_err(|e| e.to_string())?
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Config::default().0,
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let fields = config.as_object_mut().ok_or("config.json 需要一个对象")?;
    for (key, value) in updates {
        fields.insert(key.to_owned(), value);
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut file = tempfile::NamedTempFile::new_in(parent).map_err(|e| e.to_string())?;
    serde_json::to_writer_pretty(&mut file, &config).map_err(|e| e.to_string())?;
    file.write_all(b"\n")
        .and_then(|()| file.as_file().sync_all())
        .map_err(|e| e.to_string())?;
    file.persist(path).map_err(|e| e.to_string())?;
    Ok(())
}
