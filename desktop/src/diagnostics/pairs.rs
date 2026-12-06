use super::{median, name, paths, Report};
use crate::{
    landing,
    vision::{axis_components, find_dot_near, points_close, Vision},
    Config, Frame,
};
use std::path::{Path, PathBuf};

pub(super) fn paired(dir: &Path, raw: bool) -> Report<Vec<(PathBuf, PathBuf)>> {
    let mut pairs = Vec::new();
    for before in paths(
        dir,
        if raw {
            "jump_*_raw.png"
        } else {
            "*_before.png"
        },
    )? {
        let f = name(&before);
        let after = if raw {
            let Some(stem) = f
                .strip_suffix("_raw.png")
                .filter(|s| super::numbered_jump(s))
            else {
                continue;
            };
            before.with_file_name(format!("{stem}_raw_after.png"))
        } else if super::is_preview(f) {
            continue;
        } else {
            before.with_file_name(format!(
                "{}_after.png",
                f.strip_suffix("_before.png").unwrap()
            ))
        };
        if after.is_file() {
            pairs.push((before, after))
        }
    }
    Ok(pairs)
}

pub(super) fn measure(cfg: &Config, dir: &Path, tol: f64, truth: Option<bool>) -> Report<bool> {
    let mut pairs = Vec::new();
    for source in [dir, &dir.join("miss")] {
        pairs = paired(source, false)?;
        // Shared writer directories mix misses, deaths and annotated jump previews.
        // Historical hand-picked directories can contain arbitrary paired basenames.
        if pairs
            .iter()
            .any(|(p, _)| super::saved_event(name(p)).is_some())
        {
            pairs.retain(|(p, _)| super::saved_event(name(p)) == Some("miss"));
        }
        if !pairs.is_empty() {
            break;
        }
    }
    if pairs.is_empty() {
        let message = format!(
            "{} 无可测的 *_before.png / *_after.png 原图对。整局 raw 原图可用 replay-test --dir \"{}\" 重放。测量未命中请指定含 miss 现场原图的目录。",
            dir.display(), dir.display()
        );
        if truth.is_none() {
            return Err(message.into());
        }
        println!("{message}");
    }
    let mut mask_cfg = cfg.clone();
    if mask_cfg.s("landing_method") == "flow" {
        mask_cfg.0["landing_method"] = "auto".into()
    }
    let mut flow_cfg = cfg.clone();
    flow_cfg.0["landing_method"] = "flow".into();
    let mut vision = Vision::new(cfg, cfg.s("masks_backend"))?;
    let total = pairs.len();
    let (mut mask_available, mut flow_available, mut mask_hits, mut flow_hits) = (0, 0, 0, 0);
    let (mut estimates, mut observed) = (vec![], vec![]);
    println!("配对 {total} 组");
    for (before, after) in pairs {
        let (Ok(f), Ok(g)) = (Frame::read(&before), Frame::read(&after)) else {
            println!("{} 读图失败", name(&before));
            continue;
        };
        vision.reset_prior();
        let d = vision.detect(&f)?;
        let (Some(p), Some(t)) = (d.piece, d.target) else {
            println!("{} 起跳帧识别失败", name(&before));
            continue;
        };
        let end = vision.detect(&g)?;
        let Some(land) = &end.piece else {
            println!("{} 落地帧无棋子", name(&before));
            continue;
        };
        let (axis, _, _) = axis_components(t.x - p.x, t.y - p.y, cfg.f("axis_slope"));
        let mask = landing::error(&f, &g, &end, &t, &mask_cfg, axis).map(|a| a.0);
        mask_available += usize::from(mask.is_some());
        if let Some(list) = truth {
            let Some(est) = mask else {
                if list {
                    println!("{} 掩码缺测", name(&before));
                }
                continue;
            };
            let anchor = land.y;
            let center = (land.x - est * axis.0, anchor - est * axis.1);
            if let Some((x, y, _)) = find_dot_near(&g, center.0, center.1, 70., cfg)? {
                let err = (land.x - x) * axis.0 + (anchor - y) * axis.1;
                observed.push(err);
                estimates.push(est);
                println!(
                    "{} estimate={est:.1} true={err:.1} dot_offset={:.1}",
                    name(&before),
                    (center.0 - x).hypot(center.1 - y)
                )
            } else if list {
                println!("{} estimate={est:.1} 白点缺失", name(&before))
            }
        } else {
            let flow = landing::error(&f, &g, &end, &t, &flow_cfg, axis).map(|a| a.0);
            flow_available += usize::from(flow.is_some());
            mask_hits += usize::from(mask.is_some_and(|v| v.abs() < tol));
            flow_hits += usize::from(flow.is_some_and(|v| v.abs() < tol));
            let reading = |v: Option<f64>| v.map_or_else(|| "缺测".into(), |e| format!("{e:.1}"));
            println!(
                "{} mask={} phase={}",
                name(&before),
                reading(mask),
                reading(flow)
            );
        }
    }
    if truth.is_some() {
        let n = observed.len();
        println!(
            "有估计误差 {mask_available} 帧，其中白点 {n}，掩码缺测 {} 组",
            total - mask_available
        );
        if n > 0 {
            let abs: Vec<_> = observed.iter().map(|x| x.abs()).collect();
            println!(
                "估计 mean={:.2} median={:.2} 真值 mean={:.2} median={:.2} abs_median={:.1}",
                estimates.iter().sum::<f64>() / n as f64,
                median(&estimates),
                observed.iter().sum::<f64>() / n as f64,
                median(&observed),
                median(&abs)
            );
            let over = abs.iter().filter(|v| **v > tol).count();
            println!(
                "真实偏移超过 {tol}px {over}/{n} ({:.1}%)",
                100. * over as f64 / n as f64
            );
        }
    } else {
        println!("估计偏移绝对值小于 {tol}px 的比例（各按可测样本计算）");
        for (method, hits, available) in [
            ("掩码", mask_hits, mask_available),
            ("相位", flow_hits, flow_available),
        ] {
            let missing = total - available;
            if available == 0 {
                println!("{method} 无可测样本，缺测 {missing} 组");
            } else {
                println!(
                    "{method} {hits}/{available}（{:.1}%），缺测 {missing} 组",
                    100. * hits as f64 / available as f64
                );
            }
        }
    }
    Ok(true)
}
pub(super) fn replay(cfg: &Config, debug: &Path, dir: Option<&Path>, limit: usize) -> Report<bool> {
    use crate::screen::Screen;
    use std::time::Instant;
    let mut samples = Vec::new();
    if let Some(d) = dir {
        samples = paired(d, true)?
    } else {
        for d in paths(debug, "run_*")? {
            let p = paired(&d, true)?;
            if p.len() > samples.len() {
                samples = p
            }
        }
    }
    samples.truncate(limit);
    if samples.is_empty() {
        return Err("没有完整的 jump_NNN_raw.png / jump_NNN_raw_after.png 原图对".into());
    }
    let mut vision = Vision::new(cfg, cfg.s("masks_backend"))?;
    let screen = Screen::new(&crate::asset_dir().join("templates"), cfg)?;
    let load = |p: &Path| Frame::read(p)?.for_recognition(cfg);
    let (mut stable_count, mut acquired_count) = (0, 0);
    let (mut land_ms, mut acquire_ms) = (Vec::new(), Vec::new());
    println!(
        "重放目录 {}，{} 跳",
        samples[0].0.parent().unwrap().display(),
        samples.len()
    );
    for (raw, after) in &samples {
        let (Ok(a), Ok(b)) = (load(raw), load(after)) else {
            println!("{} 帧读不到", name(raw));
            continue;
        };
        vision.reset_prior();
        let t = Instant::now();
        let (start, end) = (a.motion_sample(cfg)?, b.motion_sample(cfg)?);
        let movement = start
            .iter()
            .zip(&end)
            .map(|(x, y)| u64::from(x.abs_diff(*y)))
            .sum::<u64>() as f64
            / start.len() as f64;
        let mut previous: Option<(f64, f64)> = None;
        let mut stable = 0i64;
        let needed = cfg.i("settle_frames").max(1);
        let budget =
            (cfg.f("settle_timeout_s") * 1000. / cfg.f("settle_poll_ms").max(1.)).ceil() as i64;
        // The raw pair records the endpoints only. The first after sample is compared
        // with takeoff; every subsequent after sample repeats the same recorded frame.
        if !screen.state(&b, cfg)?.is_result() {
            for poll in 1..needed.saturating_add(4).min(budget) {
                let diff = if poll == 1 { movement } else { 0. };
                if diff >= cfg.f("settle_diff_threshold") {
                    continue;
                }
                let d = vision.detect_piece_only(&b)?;
                let observed = d.piece.as_ref().map(|p| (p.x, p.y));
                let close = previous
                    .zip(observed)
                    .is_some_and(|(a, b)| points_close(a, b, cfg.f("settle_anchor_tol_px")));
                stable = if close && landing::foot(&b, &d) {
                    stable + 1
                } else {
                    0
                };
                previous = observed;
                if stable >= needed {
                    break;
                }
            }
        }
        let landed = stable >= needed;
        stable_count += usize::from(landed);
        land_ms.push(t.elapsed().as_secs_f64() * 1000.);
        vision.reset_prior();
        let t = Instant::now();
        let mut last = None;
        let mut acquired = false;
        let state = screen.state(&a, cfg)?;
        if matches!(
            state,
            crate::screen::ScreenState::Board | crate::screen::ScreenState::UnknownDark
        ) {
            for _ in 0..cfg.i("detect_retry_limit").clamp(1, 3) {
                let d = vision.detect(&a)?;
                if !state.playable(&a, cfg, &screen, &d) {
                    break;
                }
                let current = d.aim();
                if current.is_some_and(|aim| aim.confirmed(last, cfg)) {
                    acquired = true;
                    break;
                }
                last = current;
            }
        }
        acquired_count += usize::from(acquired);
        acquire_ms.push(t.elapsed().as_secs_f64() * 1000.);
        println!(
            "{} landed={landed} acquire={acquired} motion={movement:.2}",
            name(raw)
        );
    }
    let n = samples.len();
    println!("落地 {stable_count}/{n} 起跳前确认 {acquired_count}/{n}");
    if !land_ms.is_empty() {
        println!(
            "离线计算中位数（不含等待）落地 {:.0}ms 起跳确认 {:.0}ms",
            median(&land_ms),
            median(&acquire_ms)
        )
    }
    Ok(stable_count == n && acquired_count == n)
}

#[cfg(test)]
mod tests {
    #[test]
    fn distinguishes_saved_events_from_named_samples_and_previews() {
        use crate::diagnostics::saved_event;
        for (file, expected) in [
            ("miss_20261001_032322_before.png", Some("miss")),
            ("dead_20261206_171900_768933000_after.png", Some("dead")),
            ("miss_20261206_171900_768933000_diag_before.png", None),
            ("miss_20261406_171900_before.png", None),
            ("dead_leaves_before.png", None),
            ("jump_024_before.png", None),
        ] {
            assert_eq!(saved_event(file), expected, "{file}");
        }
    }

    #[test]
    fn measurement_excludes_previews_and_replay_requires_numbered_raw_pairs() {
        let d = tempfile::tempdir().unwrap();
        for stem in [
            "jump_001_raw",
            "jump_001_raw_after",
            "jump_002_before",
            "jump_002_after",
            "jump_2_before",
            "jump_2_after",
            "miss_71_diag_before",
            "miss_71_diag_after",
            "jump_003_before",
            "jump_002_raw",
            "jump_foo_raw",
            "jump_foo_raw_after",
            "jump_foo_before",
            "jump_foo_after",
            "miss_71_before",
            "miss_71_after",
            "garden_before",
            "garden_after",
            "orphan_before",
        ] {
            std::fs::write(d.path().join(format!("{stem}.png")), []).unwrap();
        }
        assert_eq!(
            super::paired(d.path(), false).unwrap(),
            ["garden", "jump_foo", "miss_71"].map(|s| (
                d.path().join(format!("{s}_before.png")),
                d.path().join(format!("{s}_after.png")),
            ))
        );
        assert_eq!(
            super::paired(d.path(), true).unwrap(),
            [(
                d.path().join("jump_001_raw.png"),
                d.path().join("jump_001_raw_after.png")
            )]
        );
    }
}
