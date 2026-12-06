use jumpbot_desktop::{
    runtime::{bench_hold_precise_ms, run_offline_sim_benchmark},
    Config,
};
use serde_json::Value;
use std::{path::Path, process::Command};

#[test]
fn offline_sim_benchmark_exceeds_97_pct_center_hit_and_99_3_landing() {
    let report = run_offline_sim_benchmark(&Config::default(), "simd")
        .expect("offline sim benchmark should succeed");
    assert!(
        report.jumps >= 150,
        "expected >= 150 jumps, got {}",
        report.jumps
    );
    assert!(
        report.hit_rate_pct > 97.0,
        "expected hit_rate_pct > 97.0, got {:.3}",
        report.hit_rate_pct
    );
    assert!(
        report.landing_rate_pct >= 99.3,
        "expected landing_rate_pct >= 99.3, got {:.3}",
        report.landing_rate_pct
    );
    assert!(
        report.calibrator_left_promoted,
        "expected calibrator_left_promoted to be true"
    );
    assert!(
        report.calibrator_right_promoted,
        "expected calibrator_right_promoted to be true"
    );
    assert!(
        report.mlp_holdout_evaluations > 0,
        "expected a completed MLP holdout evaluation on this simulation corpus"
    );
    assert!(
        report.mlp_infer_us_mean < 5.0,
        "expected mlp_infer_us_mean < 5.0 us, got {:.3}",
        report.mlp_infer_us_mean
    );

    for category in [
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
        let stats = report
            .per_category_breakdown
            .get(category)
            .unwrap_or_else(|| panic!("missing per_category_breakdown entry for {category}"));
        assert!(
            stats.jumps > 0,
            "expected non-zero jumps for category {category}"
        );
    }
}

#[test]
fn hold_precise_sub_ms_timing_across_jump_durations() {
    let targets = [60.0, 150.0, 350.0, 700.0, 1100.0];
    let samples = bench_hold_precise_ms(&targets);
    assert_eq!(samples.len(), targets.len());
    let mut errors: Vec<f64> = samples
        .iter()
        .map(|&(target, actual)| (actual - target).abs())
        .collect();
    errors.sort_by(f64::total_cmp);
    let n = errors.len();
    let median = (errors[n / 2] + errors[(n - 1) / 2]) / 2.0;
    let p95 = errors[(n * 95).div_ceil(100) - 1];
    assert!(
        median < 1.0,
        "expected median |actual - target| < 1.0 ms, got {median:.3} ms (samples={samples:?})"
    );
    assert!(
        p95 < 2.0,
        "expected p95 |actual - target| < 2.0 ms, got {p95:.3} ms (samples={samples:?})"
    );
}

#[test]
fn cli_bench_sim_and_narrow_pylon_golden_smoke() {
    let exe = env!("CARGO_BIN_EXE_jumpbot");

    let sim_out = Command::new(exe)
        .env("JUMPBOT_NO_INPUT", "1")
        .args(["--backend", "simd", "--no-cuda", "--no-opencl", "--bench-sim"])
        .output()
        .expect("spawn jumpbot --bench-sim");
    assert!(
        sim_out.status.success(),
        "jumpbot --bench-sim failed ({}): {}",
        sim_out.status,
        String::from_utf8_lossy(&sim_out.stderr)
    );
    let sim_stdout = String::from_utf8(sim_out.stdout).expect("utf8 stdout");
    let sim_line = sim_stdout
        .lines()
        .rev()
        .find(|l| l.trim_start().starts_with('{'))
        .expect("non-empty --bench-sim JSON line");
    let sim_val: Value = serde_json::from_str(sim_line).expect("valid --bench-sim JSON");
    assert!(
        sim_val["jumps"].as_u64().unwrap_or(0) >= 150,
        "CLI bench-sim jumps < 150: {sim_val}"
    );
    assert!(
        sim_val["hit_rate_pct"].as_f64().unwrap_or(0.0) > 97.0,
        "CLI bench-sim hit_rate_pct <= 97.0: {sim_val}"
    );
    assert!(
        sim_val["landing_rate_pct"].as_f64().unwrap_or(0.0) >= 99.3,
        "CLI bench-sim landing_rate_pct < 99.3: {sim_val}"
    );

    assert!(sim_val["mlp_holdout_evaluations"].as_u64().is_some_and(|n| n > 0));
    assert!(sim_val["mlp_promoted"].is_boolean());

    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../tests/fixtures/skin-gold-narrow-pylon.png");
    assert!(
        fixture.is_file(),
        "missing fixture {}",
        fixture.display()
    );
    let img_out = Command::new(exe)
        .env("JUMPBOT_NO_INPUT", "1")
        .args(["--backend", "simd", "--no-cuda", "--no-opencl", "--image"])
        .arg(&fixture)
        .output()
        .expect("spawn jumpbot --image skin-gold-narrow-pylon.png");
    assert!(
        img_out.status.success(),
        "jumpbot --image failed ({}): {}",
        img_out.status,
        String::from_utf8_lossy(&img_out.stderr)
    );
    let img_stdout = String::from_utf8(img_out.stdout).expect("utf8 stdout");
    let img_line = img_stdout
        .lines()
        .rev()
        .find(|l| l.trim_start().starts_with('{'))
        .expect("non-empty --image JSON line");
    let img_val: Value = serde_json::from_str(img_line).expect("valid --image JSON");
    assert!(
        !img_val["target"]["dot"].is_null(),
        "expected narrow pylon target.dot to be non-null: {img_val}"
    );
}
