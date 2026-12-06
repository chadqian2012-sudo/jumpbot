use super::{name, paths, Class, Report};
use crate::{
    vision::{find_dot_near, Vision},
    Config, Frame,
};
use chrono::{NaiveDateTime, NaiveTime, TimeDelta};
use regex::Regex;
use std::{
    collections::BTreeMap,
    fs,
    io::ErrorKind,
    path::{Path, PathBuf},
};

// Both writers use local time. Rust adds nine fractional digits and the CSV adds a PID.
fn stamp(id: &str) -> Option<NaiveDateTime> {
    let fmt = match id.len() {
        15 => "%Y%m%d_%H%M%S",
        25 => "%Y%m%d_%H%M%S_%f",
        _ => return None,
    };
    NaiveDateTime::parse_from_str(id, fmt).ok()
}

fn run_start(csv: &Path) -> Option<NaiveDateTime> {
    let id = csv.file_stem()?.to_str()?.strip_prefix("run_")?;
    if id.len() == 15 {
        return stamp(id);
    }
    let (id, pid) = id.rsplit_once('_')?;
    pid.parse::<u32>().ok()?;
    stamp(id).filter(|_| id.len() == 25)
}

struct Miss {
    index: u64,
    actual_hold: Option<f64>,
    selected: Option<usize>,
}

#[derive(serde::Deserialize)]
struct FrameReport {
    jump_index: u64,
    tag: Option<String>,
    id: Option<String>,
    result: Option<String>,
    timing: Option<Hold>,
}

#[derive(serde::Deserialize)]
struct Hold {
    actual_hold_ms: Option<f64>,
}

pub(super) fn run(
    cfg: &Config,
    csv_path: &Path,
    dirs: &[PathBuf],
    class: Class,
    limit: usize,
) -> Report<()> {
    let tag = Regex::new(r"tb=-?\d+,-?\d+,(\d+),(\d+)\s+tw=(\d+)")?;
    let center = Regex::new(r"\[center x(\d+)(?:\(重同步\))?\]")?;
    let mut csv = csv::ReaderBuilder::new()
        .flexible(true)
        .from_path(csv_path)?;
    let header = csv.headers()?.clone();
    let col = |key: &str| header.iter().position(|s| s == key);
    let start = run_start(csv_path);
    if start.is_none() {
        eprintln!("CSV 文件名缺少可识别的运行开始时间，无法核对截图日期。请保留原始 run_*.csv 文件名；本次选中记录均计为缺帧。");
    }
    // A seconds-only historical PNG can fall inside two consecutive runs' time windows.
    // Use sibling filenames for the upper bound without opening other logs.
    let mut next_start = None;
    if let Some(start) = start {
        let parent = csv_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        next_start = paths(parent, "run_*.csv")?
            .iter()
            .filter(|p| p.file_name() != csv_path.file_name())
            .filter_map(|p| run_start(p))
            .filter(|s| *s >= start)
            .min();
    }
    let mut last = start;
    let mut misses: BTreeMap<i64, Vec<Miss>> = BTreeMap::new();
    let actual_hold = col("actual_hold_ms");
    let index = col("index");
    let time = col("timestamp");
    let score_col = col("score");
    let result = col("result");
    let note = col("note");
    let modern = col("mask_backend").is_some();
    let mut previous = None;
    let mut streak = 0i64;
    let mut selected = Vec::new();
    let gate = cfg.f("center_dot_ratio_gate");
    for record in csv.records() {
        let row = record?;
        let field = |i: Option<usize>| i.and_then(|i| row.get(i)).unwrap_or("");
        let row_time = last
            .zip(NaiveTime::parse_from_str(field(time), "%H:%M:%S").ok())
            .and_then(|(prev, t)| {
                let date = if t < prev.time() && prev.time() - t > TimeDelta::hours(12) {
                    prev.date().succ_opt()?
                } else {
                    prev.date()
                };
                Some(date.and_time(t))
            });
        if row_time.is_some() {
            last = row_time;
        }
        let notes = field(note);
        let landed = field(result).trim() == "landed";
        let score = field(score_col)
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .map(|s| s as i64);
        // Historical logs infer a label from consecutive scores. New logs have an explicit
        // judgement and may span a pause, so only their recorded [center]/[miss] is authoritative.
        let prev = previous;
        previous = score;
        if !landed {
            previous = None;
            streak = 0;
            continue;
        }
        let label = if notes.contains("[miss]") {
            streak = 0;
            0
        } else if let Some(m) = center.captures(notes) {
            streak = m[1].parse::<i64>()?.min(16);
            1
        } else if modern {
            -1
        } else {
            let Some((now, prev)) = score.zip(prev).filter(|(now, prev)| now >= prev) else {
                streak = 0;
                continue;
            };
            let d = now.saturating_sub(prev);
            if d == 1 {
                streak = 0;
                0
            } else if d == ((streak + 1) * 2).min(32) {
                streak += 1;
                1
            } else if (4..=32).contains(&d) && d % 2 == 0 {
                streak = d / 2;
                1
            } else {
                -1
            }
        };
        // Record all plausible owners before applying geometry, class or output limits.
        let owner = if label == 0 {
            row_time
                .zip(field(index).parse::<u64>().ok())
                .and_then(|(t, index)| {
                    let rows = misses.entry(t.and_utc().timestamp()).or_default();
                    rows.push(Miss {
                        index,
                        actual_hold: field(actual_hold).parse().ok(),
                        selected: None,
                    });
                    rows.last_mut()
                })
        } else {
            None
        };
        if limit != 0 && selected.len() >= limit {
            continue;
        }
        let Some(m) = tag.captures(notes) else {
            continue;
        };
        let w = m[1].parse::<i32>()?;
        let h = m[2].parse::<i32>()?;
        let tw = m[3].parse::<f64>()?;
        let ratio = tw / f64::from(w.max(1));
        if match class {
            Class::LowRatio => ratio >= gate,
            Class::Normal => ratio < gate,
            Class::Miss => label != 0,
            Class::All => false,
        } {
            continue;
        }
        if let Some(owner) = owner {
            owner.selected = Some(selected.len());
        }
        selected.push((field(index).to_owned(), label, w, h, ratio));
    }
    let mut matches = vec![Vec::new(); selected.len()];
    for dir in dirs {
        for p in paths(dir, "miss_*_before.png")? {
            let Some(id) = name(&p)
                .strip_prefix("miss_")
                .and_then(|s| s.strip_suffix("_before.png"))
            else {
                continue;
            };
            let Some(t) = stamp(id)
                .filter(|t| start.is_some_and(|s| *t >= s) && next_start.is_none_or(|s| *t < s))
            else {
                continue;
            };
            let second = t.and_utc().timestamp();
            // Historical Python timestamps the row before saving the PNG. Rust timestamps it after.
            let range = if id.len() == 15 {
                second - 2..=second + 2
            } else {
                second..=second + 2
            };
            let mut owners: Vec<_> = misses.range(range).flat_map(|(_, rows)| rows).collect();
            if !owners.iter().any(|o| o.selected.is_some()) {
                continue;
            }
            match fs::read(p.with_file_name(format!("miss_{id}_diag.json"))) {
                Ok(bytes) => {
                    let Ok(report) = serde_json::from_slice::<FrameReport>(&bytes) else {
                        continue;
                    };
                    if report.id.as_deref().is_some_and(|s| s != id)
                        || report.tag.as_deref().is_some_and(|s| s != "miss")
                        || report.result.as_deref().is_some_and(|s| s != "landed")
                    {
                        continue;
                    }
                    // Records writes actual hold to two decimal places; the JSON retains full precision.
                    let hold = report.timing.and_then(|v| v.actual_hold_ms);
                    owners.retain(|o| {
                        o.index == report.jump_index
                            && o.actual_hold
                                .zip(hold)
                                .is_none_or(|(csv, raw)| (csv - raw).abs() <= 0.005000001)
                    });
                }
                Err(e) if e.kind() == ErrorKind::NotFound => {}
                Err(e) => return Err(e.into()),
            }
            let unique = owners.len() == 1;
            for i in owners.into_iter().filter_map(|o| o.selected) {
                matches[i].push(unique.then(|| p.clone()));
            }
        }
    }
    let mut vision = Vision::new(cfg, cfg.s("masks_backend"))?;
    let mut available = 0;
    let mut shifts = Vec::new();
    for ((id, label, w, h, ratio), candidates) in selected.iter().zip(matches) {
        let [Some(p)] = candidates.as_slice() else {
            continue;
        };
        let Ok(frame) = Frame::read(p) else { continue };
        available += 1;
        vision.reset_prior();
        let Some(target) = vision.detect(&frame)?.target else {
            continue;
        };
        let radius = cfg.f("center_dot_max_offset_px");
        if radius <= 0. {
            continue;
        }
        if let Some((x, y, _)) = find_dot_near(&frame, target.x, target.y, radius, cfg)? {
            shifts.push(((x - target.x).hypot(y - target.y), id, label, w, h, ratio))
        }
    }
    println!(
        "选中 {}，有现场帧 {available}，缺帧 {}，中心标记 {}/{available} ({:.1}%)",
        selected.len(),
        selected.len() - available,
        shifts.len(),
        100. * shifts.len() as f64 / available.max(1) as f64
    );
    shifts.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (d, id, label, w, h, r) in shifts.iter().take(20) {
        println!("index={id} label={label} bbox={w}x{h} ratio={r:.2} shift={d:.1}")
    }
    if !shifts.is_empty() {
        println!(
            "位移均值 {:.1}px，超过 20px 共 {} 个",
            shifts.iter().map(|s| s.0).sum::<f64>() / shifts.len() as f64,
            shifts.iter().filter(|s| s.0 > 20.).count()
        )
    }
    Ok(())
}
