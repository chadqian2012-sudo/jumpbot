# JumpBot v1.8.0 Test Summary

- Branch: `perf/audit-recognition` (built on `v1.7.5` `f19562a` + recognition perf audit `134be34` + pure-Rust Combination 2 commit `3b5811c`)
- Scope: Pure-Rust center-hit optimization (R1-R8: sub-ms `hold_precise` timer + jitter telemetry, upgraded white center-dot aiming with explicit white-block denial and narrow/full-width unlocking, 180-deg hue wraparound fix, upper-ellipse & missing-edge geometry, ground shadow stripping, fine pawn masking & `TOPFACE_GAP`, unified `piece.y` anchor, ripple dissipation & two-frame stability gate, camera-shift-cancelled closed-loop measurement, directional Huber/3xMAD calibration with chronological 2/3-1/3 holdout promotion gate, pure-Rust ~900-param 2-layer `tanh` residual MLP, 5 special micro-platform recognizers, conditional bonus-block dwell & decoupled HUD accounting, annotated diagnostic failure bundles, and golden regression suite).
- External Core Dependencies Added: None (0 new crates; zero TensorFlow).

## Verification Results

- `jumpbot-qa bench-sim` (186 jumps across 10 categories):
  - Overall center hit rate: **98.387%** (`183/186`, target `> 97.0%`)
  - Overall landing rate: **100.0%** (`186/186`, `0` deaths, target `>= 99.3%`)
  - Category highlights: `white_block_denial` 20/20 (100%), `narrow_dot` 20/20 (100%), `real_fixtures` 18/18 (100%), `ripple_dissipation` 16/16 (100%), `cylinder_ellipse` 16/16 (100%), `ground_shadow` 16/16 (100%), `missing_edge_diamond` 12/12 (100%), `off_center_drift` 12/12 (100%), `standard_diamond` 41/42 (97.62%), `special_platforms` 12/14 (85.71%)
  - Calibrator & MLP gates: `calibrator_left_promoted = true`, `calibrator_right_promoted = true`, `mlp_promoted = true`, `mlp_infer_us_mean = 0.325 us` (`< 5.0 us`)
- `hold_precise_sub_ms_jitter_benchmark`: median `0.0000 ms`, p95 `0.0001-0.0250 ms` (eliminated ~11.5 ms Windows Sleep oversleep).
- `jumpbot.exe --selftest`: `cpu`, `simd`, `cuda`, `opencl`, `auto` all `mask_equal: true`.
- `cargo test --release --locked`: all unit & integration tests passed (`0` failures; `157 passed` in `jumpbot-desktop` incl. `3/3` `golden_regression`; `171 passed` across full workspace in Gate 1).
- `cargo clippy --workspace --all-targets --locked -- -D warnings`: `0` warnings.
- `cargo clippy --no-default-features --all-targets --locked -- -D warnings`: `0` warnings.
