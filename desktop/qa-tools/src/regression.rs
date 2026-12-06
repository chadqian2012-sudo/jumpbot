//! Offline child processes keep the candidate and the oracle in independent address spaces.
use super::*;
use clap::Args;
use std::{
    collections::{BTreeMap, BTreeSet},
    process::Command,
};
use walkdir::WalkDir;
#[derive(Args)]
pub struct Images {
    #[arg(long)]
    exe: PathBuf,
    #[arg(long, required = true)]
    dataset: Vec<PathBuf>,
    #[arg(long)]
    out: PathBuf,
    #[arg(long,default_value_t=1,value_parser=clap::value_parser!(u32).range(1..))]
    repeat: u32,
}
#[derive(Args)]
pub struct Skin {
    #[command(flatten)]
    images: Images,
    /// Independent baseline package, worker executable or frozen decisions JSONL.
    #[arg(long)]
    baseline: PathBuf,
}
#[derive(Args)]
pub struct Backends {
    #[command(flatten)]
    images: Images,
    #[arg(long,value_delimiter=',',default_value="cpu,simd",value_parser=["cpu","simd","auto","cuda","gpu","opencl"])]
    backend: Vec<String>,
}
#[derive(Args)]
pub struct BenchSim {
    #[arg(long)]
    exe: PathBuf,
    #[arg(long)]
    out: Option<PathBuf>,
    #[arg(long, default_value = "simd", value_parser = ["cpu", "simd", "auto", "cuda", "gpu", "opencl"])]
    backend: String,
}
fn clean(p: &Path) -> bool {
    let s = p.to_string_lossy().to_lowercase();
    let name = p
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_lowercase();
    if !name.ends_with(".png")
        || [
            "annotated",
            "mask",
            "digit",
            "zoom",
            "hud",
            "score",
            "center_check",
            "chk_",
            "verify_",
            "piece_",
            "edge_",
            "block_",
            "green_",
            "white_",
            "dbg26",
        ]
        .iter()
        .any(|pat| s.contains(pat))
    {
        return false;
    }
    name.starts_with("purple-")
        || name.starts_with("skin-")
        || matches!(name.as_str(), "probe.png" | "before.png")
        || ["jump_", "dry_", "sample_", "fail_", "after_"]
            .iter()
            .any(|prefix| {
                name.starts_with(prefix) && (!name.starts_with("jump_") || name.contains("_raw"))
            })
}
impl Images {
    fn files(&self) -> Result<Vec<PathBuf>> {
        let mut result = BTreeSet::new();
        for path in &self.dataset {
            if path.is_file() {
                if !clean(path) {
                    return Err(format!("Expected a clean game frame: {}", path.display()).into());
                }
                result.insert(path.canonicalize()?);
            } else {
                for item in WalkDir::new(path) {
                    let e = item?;
                    if e.file_type().is_file() && clean(e.path()) {
                        result.insert(e.path().canonicalize()?);
                    }
                }
            }
        }
        if result.is_empty() {
            return Err("No clean game frames".into());
        }
        Ok(result.into_iter().collect())
    }
    fn write(&self, s: &Value) -> Result<()> {
        if let Some(p) = self.out.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(p)?;
        }
        save(&self.out, s)?;
        println!("{}", self.out.display());
        Ok(())
    }
}
fn exe(path: &Path) -> Result<PathBuf> {
    Ok(if path.is_dir() {
        path.join("jumpbot.exe")
    } else {
        path.to_path_buf()
    }
    .canonicalize()?)
}
fn rows(exe: &Path, files: &[PathBuf], backend: &str, repeat: u32) -> Result<Vec<Value>> {
    let mut all = vec![];
    for batch in files.chunks(10) {
        let mut cmd = Command::new(exe);
        cmd.env("JUMPBOT_NO_INPUT", "1").args([
            "--backend",
            backend,
            "--bench-repeat",
            &repeat.to_string(),
        ]);
        if matches!(backend, "simd" | "cpu") {
            cmd.args(["--no-cuda", "--no-opencl"]);
        }
        for p in batch {
            cmd.arg("--image").arg(p);
        }
        let o = cmd.output()?;
        if !o.status.success() {
            return Err(format!(
                "{} {backend} exited {}: {}",
                exe.display(),
                o.status,
                String::from_utf8_lossy(&o.stderr)
            )
            .into());
        }
        let records = String::from_utf8(o.stdout)?
            .lines()
            .map(serde_json::from_str)
            .collect::<std::result::Result<Vec<Value>, _>>()?;
        if records.len() != batch.len() {
            return Err("Incomplete offline CLI output".into());
        }
        for (p, row) in batch.iter().zip(&records) {
            if Path::new(row["image"].as_str().ok_or("Missing image")?).canonicalize()? != *p {
                return Err("Wrong image in CLI output".into());
            }
            for k in [
                "piece",
                "target",
                "hold_ms",
                "score",
                "piece_mask_crc32",
                "block_mask_crc32",
                "backend",
                "detect_us",
            ] {
                if row.get(k).is_none() {
                    return Err(format!("Missing {k} in CLI output").into());
                }
            }
        }
        all.extend(records);
    }
    Ok(all)
}
fn equals(a: &Value, b: &Value) -> bool {
    match a {
        Value::Number(n) => n
            .as_f64()
            .zip(b.as_f64())
            .is_some_and(|(x, y)| (x - y).abs() < 1.0e-6),
        Value::Object(map) => {
            b.is_object()
                && map
                    .iter()
                    .all(|(k, x)| b.get(k).is_some_and(|y| equals(x, y)))
        }
        Value::Array(arr) => b
            .as_array()
            .is_some_and(|v| v.len() == arr.len() && arr.iter().zip(v).all(|(x, y)| equals(x, y))),
        _ => a == b,
    }
}
fn timings(rows: &[Value]) -> Value {
    let mut t: Vec<_> = rows
        .iter()
        .filter_map(|r| r["detect_us"].as_array())
        .flatten()
        .filter_map(Value::as_f64)
        .collect();
    t.sort_by(f64::total_cmp);
    if t.is_empty() {
        return Value::Null;
    }
    let middle = t.len() / 2;
    json!({"samples":t.len(),"median_us":(t[middle]+t[(t.len()-1)/2])/2.,"p95_us":t[(t.len()*95).div_ceil(100)-1]})
}
fn compare(paths: &[PathBuf], old: &[Value], new: &[Value]) -> Result<Value> {
    let (mut changed, mut lost, mut added, mut masks, mut score, mut holds) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    let (mut a, mut b) = (0, 0);
    for ((path, before), after) in paths.iter().zip(old).zip(new) {
        let old_target = !before["target"].is_null();
        let new_target = !after["target"].is_null();
        a += usize::from(old_target);
        b += usize::from(new_target);
        for k in ["piece", "target", "score"] {
            if before.get(k).is_none() {
                return Err(format!("Missing baseline {k} for {}", path.display()).into());
            }
        }
        let entry = json!({"path":path,"before":{"piece":before["piece"],"target":before["target"]},"after":{"piece":after["piece"],"target":after["target"]}});
        if !equals(&before["piece"], &after["piece"])
            || !equals(&before["target"], &after["target"])
        {
            changed.push(entry.clone());
        }
        if old_target && !new_target {
            lost.push(entry.clone());
        }
        if !old_target && new_target {
            added.push(entry);
        }
        let mut different = false;
        for (k, legacy) in [
            ("piece_mask_crc32", "piece_mask"),
            ("block_mask_crc32", "block_mask"),
        ] {
            let expected = before
                .get(k)
                .or_else(|| before.get(legacy))
                .and_then(Value::as_u64)
                .ok_or("Missing baseline mask CRC")?;
            different |= after[k].as_u64() != Some(expected);
        }
        if different {
            masks.push(path);
        }
        if !equals(&before["score"], &after["score"]) {
            score.push(path);
        }
        if let Some(old) = before.get("hold_ms") {
            if !equals(old, &after["hold_ms"]) {
                holds.push(json!({"path":path,"before":old,"after":after["hold_ms"]}));
            }
        }
    }
    Ok(
        json!({"frames":paths.len(),"baseline_positive":a,"candidate_positive":b,"changed":changed,"lost":lost,"added":added,"raw_mask_changes":masks,"score_changes":score,"hold_changes":holds,"baseline_timing":timings(old),"candidate_timing":timings(new)}),
    )
}
pub fn skin(s: Skin) -> Result<bool> {
    let paths = s.images.files()?;
    let candidate = exe(&s.images.exe)?;
    let baseline = s.baseline.canonicalize()?;
    let file = if baseline.is_dir() && baseline.join("v1.3-decisions.jsonl").is_file() {
        baseline.join("v1.3-decisions.jsonl")
    } else {
        baseline.clone()
    };
    let reference = if file.extension().is_some_and(|e| e == "jsonl") {
        let mut map = BTreeMap::new();
        for line in fs::read_to_string(&file)?.lines() {
            let v: Value = serde_json::from_str(line)?;
            let name = v
                .get("file")
                .and_then(Value::as_str)
                .ok_or("Missing frozen frame name")?
                .to_owned();
            if map.insert(name, v).is_some() {
                return Err("Duplicate frozen reference".into());
            }
        }
        paths
            .iter()
            .map(|p| {
                map.remove(&p.file_name().unwrap().to_string_lossy().into_owned())
                    .ok_or_else(|| {
                        format!("Missing or duplicate baseline frame {}", p.display()).into()
                    })
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        let old = exe(&file)?;
        if old == candidate {
            return Err("Independent baseline required".into());
        }
        rows(&old, &paths, "simd", s.images.repeat)?
    };
    let new = rows(&candidate, &paths, "simd", s.images.repeat)?;
    let mut summary = compare(&paths, &reference, &new)?;
    let annotated = file.extension().is_some_and(|ext| ext == "jsonl");
    let ok = (!annotated || summary["changed"] == json!([]))
        && ["lost", "raw_mask_changes", "score_changes"]
            .iter()
            .all(|k| summary[*k] == json!([]));
    summary["baseline_sha256"] = sha(&if file.is_dir() { exe(&file)? } else { file })?.into();
    summary["candidate_sha256"] = sha(&candidate)?.into();
    summary["passed"] = ok.into();
    s.images.write(&summary)?;
    Ok(ok)
}
fn backend_matches(requested: &str, actual: &str) -> bool {
    match requested {
        "auto" => matches!(actual, "cpu" | "simd" | "cuda" | "gpu" | "opencl"),
        "cuda" | "gpu" => matches!(actual, "cuda" | "gpu"),
        _ => requested == actual,
    }
}
pub fn backends(s: Backends) -> Result<bool> {
    let paths = s.images.files()?;
    let exe = exe(&s.images.exe)?;
    let reference = rows(&exe, &paths, "simd", s.images.repeat)?;
    let mut report =
        json!({"source_sha256":sha(&exe)?,"verified_frames":paths.len(),"backends":{}});
    let mut ok = reference.iter().all(|v| v["backend"] == "simd");
    for backend in &s.backend {
        let values = if backend == "simd" {
            reference.clone()
        } else {
            rows(&exe, &paths, backend, s.images.repeat)?
        };
        let mut diff = compare(&paths, &reference, &values)?;
        let actual: BTreeSet<_> = values
            .iter()
            .filter_map(|v| v["backend"].as_str())
            .collect();
        let selected = values.iter().all(|v| {
            v["backend"]
                .as_str()
                .is_some_and(|v| backend_matches(backend, v))
        });
        let equal = selected
            && [
                "changed",
                "raw_mask_changes",
                "score_changes",
                "hold_changes",
            ]
            .iter()
            .all(|k| diff[*k] == json!([]));
        ok &= equal;
        diff["actual"] = json!(actual);
        diff["passed"] = equal.into();
        report["backends"][backend] = diff;
    }
    report["passed"] = ok.into();
    s.images.write(&report)?;
    Ok(ok)
}
fn bench_sim_passes_thresholds(report: &Value, backend: &str) -> bool {
    let jumps = report["jumps"].as_u64().unwrap_or(0);
    let hit_rate = report["hit_rate_pct"].as_f64().unwrap_or(0.0);
    let landing_rate = report["landing_rate_pct"].as_f64().unwrap_or(0.0);
    let mlp_infer_us = report["mlp_infer_us_mean"]
        .as_f64()
        .unwrap_or(f64::INFINITY);
    let selected = report["backend"]
        .as_str()
        .is_some_and(|v| backend_matches(backend, v));
    let categories = &report["per_category_breakdown"];
    selected
        && jumps >= 150
        && hit_rate > 97.0
        && hit_rate <= 100.0
        && (99.3..=100.0).contains(&landing_rate)
        && (0.0..5.0).contains(&mlp_infer_us)
        && report["calibrator_left_promoted"] == true
        && report["calibrator_right_promoted"] == true
        && report["mlp_holdout_evaluations"].as_u64().is_some_and(|n| n > 0)
        && report["mlp_promoted"].is_boolean()
        && [
            "standard_diamond",
            "narrow_dot",
            "white_block_denial",
            "ripple_dissipation",
            "ground_shadow",
            "cylinder_ellipse",
            "missing_edge_diamond",
            "special_platforms",
            "off_center_drift",
            "real_fixtures",
        ]
        .iter()
        .all(|k| categories[*k]["jumps"].as_u64().is_some_and(|n| n > 0))
}
fn parse_bench_sim_stdout(stdout: &str) -> Result<Value> {
    let line = stdout
        .lines()
        .rev()
        .find(|l| l.trim_start().starts_with('{'))
        .ok_or("Missing JSON line in --bench-sim output")?;
    Ok(serde_json::from_str(line)?)
}
pub fn bench_sim(b: BenchSim) -> Result<bool> {
    let exe = exe(&b.exe)?;
    let mut cmd = Command::new(&exe);
    cmd.env("JUMPBOT_NO_INPUT", "1")
        .args(["--backend", &b.backend]);
    if matches!(b.backend.as_str(), "simd" | "cpu") {
        cmd.args(["--no-cuda", "--no-opencl"]);
    }
    cmd.arg("--bench-sim");
    let o = cmd.output()?;
    if !o.status.success() {
        return Err(format!(
            "{} {} --bench-sim exited {}: {}",
            exe.display(),
            b.backend,
            o.status,
            String::from_utf8_lossy(&o.stderr)
        )
        .into());
    }
    let stdout = String::from_utf8(o.stdout)?;
    let mut report = parse_bench_sim_stdout(&stdout)?;
    let ok = bench_sim_passes_thresholds(&report, &b.backend);
    report["passed"] = ok.into();
    report["candidate_sha256"] = sha(&exe)?.into();
    if let Some(out) = &b.out {
        if let Some(p) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(p)?;
        }
        save(out, &report)?;
    }
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(ok)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn added_target_and_raw_mask_change_stay_visible() {
        let old =
            json!({"piece":null,"target":null,"score":null,"piece_mask":123,"block_mask":456});
        let new = json!({"piece":null,"target":{"x":1},"score":null,"piece_mask_crc32":123,"block_mask_crc32":457});
        let report = compare(&[PathBuf::from("fall.png")], &[old], &[new]).unwrap();
        assert_eq!(report["added"].as_array().unwrap().len(), 1);
        assert_eq!(report["changed"].as_array().unwrap().len(), 1);
        assert_eq!(report["raw_mask_changes"], json!(["fall.png"]));
        assert_eq!(report["lost"], json!([]));
        assert!(!clean(Path::new("debug/masks/jump_001_raw.png")));
        assert!(!clean(Path::new("debug/jump_001_after.png")));
        assert!(clean(Path::new("debug/run_1/jump_001_raw_after.png")));
    }

    #[test]
    fn bench_sim_passes_thresholds_validates_bounds() {
        let mut passing = json!({
            "backend": "simd", "jumps": 160, "hit_rate_pct": 97.5, "landing_rate_pct": 99.3,
            "mlp_infer_us_mean": 1.2, "calibrator_left_promoted": true,
            "calibrator_right_promoted": true, "mlp_promoted": false, "mlp_holdout_evaluations": 1
        });
        for category in [
            "standard_diamond",
            "narrow_dot",
            "white_block_denial",
            "ripple_dissipation",
            "ground_shadow",
            "cylinder_ellipse",
            "missing_edge_diamond",
            "special_platforms",
            "off_center_drift",
            "real_fixtures",
        ] {
            passing["per_category_breakdown"][category] = json!({"jumps":16});
        }
        assert!(bench_sim_passes_thresholds(&passing, "simd"));
        passing["mlp_promoted"] = true.into();
        assert!(bench_sim_passes_thresholds(&passing, "simd"));
        assert!(!bench_sim_passes_thresholds(&passing, "opencl"));
        for (key, value) in [
            ("jumps", json!(149)),
            ("hit_rate_pct", json!(97.0)),
            ("landing_rate_pct", json!(99.2)),
            ("mlp_infer_us_mean", json!(5.0)),
            ("mlp_holdout_evaluations", json!(0)),
            ("mlp_holdout_evaluations", Value::Null),
            ("mlp_promoted", json!("false")),
            ("mlp_promoted", Value::Null),
            ("calibrator_left_promoted", json!(false)),
            ("calibrator_right_promoted", json!(false)),
        ] {
            let mut invalid = passing.clone();
            invalid[key] = value;
            assert!(!bench_sim_passes_thresholds(&invalid, "simd"), "{key}");
        }
        passing["per_category_breakdown"]["real_fixtures"]["jumps"] = 0.into();
        assert!(!bench_sim_passes_thresholds(&passing, "simd"));

        let parsed = parse_bench_sim_stdout(
            "日志 C:\\temp\\run.csv\n{\"jumps\":160,\"hit_rate_pct\":98.1,\"landing_rate_pct\":100.0,\"mlp_infer_us_mean\":1.1}\n",
        )
        .unwrap();
        assert_eq!(parsed["jumps"], 160);
        assert!(!bench_sim_passes_thresholds(&parsed, "simd"));
    }
}
