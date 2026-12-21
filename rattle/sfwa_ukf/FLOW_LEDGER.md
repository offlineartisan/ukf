# `sfwa_ukf` — `rattle-dsp-flow` Ledger

## Stage 1: Oracle Freeze
- **Upstream**: `sfwa/ukf` (`3c3f2e4d358b51dd8d284e45e1d0daacf4a39c3b`, header-only C++17 Square-Root UKF), `upstream/` untouched.
- **Compiler & flags**: `g++ 16.2.1 -std=c++17 -O2 -fno-fast-math -ffp-contract=off -DEIGEN_DONT_VECTORIZE -DUKF_DOUBLE_PRECISION`, using Eigen 3.4.90 headers from `dsp_flow/tinympc/upstream/include/Eigen`.
- **Contract**: **Regime B (`f64`)** — `0 ULP` exact on `lower_factor` (`37×12`, `49×16`, `12×12` zero) and `rank_update_lower` (`+1.0` orthogonal update & `-1.0` hyperbolic downdate); `<= 1e-12` max abs error on the 200-step 12-state RK4 `SquareRootCore` trajectory (`0` NaN/Inf, strictly lower-triangular nonnegative-diagonal covariance roots).
- **Determinism & SHA-256**: 2 independent runs diffed cleanly (`0` diffs); 11 binary files (`4` inputs, `7` goldens) verified in `oracle/sha256sums.txt`.

## Stage 2: Pure-Rust GEDK Port + Baseline Snapshot
- **Crate**: `dsp_flow/sfwa_ukf/gedk_app/` (`sfwa_ukf_gedk`, zero crates.io deps beyond `gedk = { path = "/home/offlineartisan/.t3/projects/gedk/crates/gedk", default-features = false }`, `[features] default = []; rattle = []`).
- **Tests**: `3 passed, 0 failed` (`cargo test --offline --release`, `0` warnings in `sfwa_ukf_gedk`):
  - `qr_37x12_L`, `qr_49x16_L`, `rank_up_12x12`, `rank_down_12x12`, `edge_zero_qr_12x12`: **`0.000e0` / `0 ULP`**.
  - `ukf12_traj_200x12`: **`max_abs = 1.581e-13`** (`0` non-finite).
  - `ukf12_final_root_12x12`: **`max_abs = 7.730e-15`** (strictly lower-triangular, nonnegative diagonal).
- **Untouched baseline snapshot**: `gedk_app/orig_snapshot/dsp.rs` (exact copy of Stage 2 `src/dsp.rs`).
- **Pinned CPU-0 baseline (`taskset -c 0 ... bench_baseline`, median of 11 trials)**:
  - `qr_37x12`: `2.09 us`
  - `qr_49x16`: `4.68 us`
  - `rank_up_12x6`: `1.11 us`
  - `rank_down_12x6`: `0.81 us`
  - `ukf12_200steps`: `1029.38 us`
  - `end_to_end_sum`: `1038.06 us`

## Stages 3–6: Proved Rattle Kernels, Optimization, FFI Wiring & Pure-Rust Backport
- **Proved Rattle Crates (`prototypes/sfwa_ukf/`, `#![total]`, `proved = True`, `0` axioms / `0` forbidden tokens, `0` `dup_scan.py` hits):**
  - `//sfwa_ukf/base:sfwa_ukf_base` (`sfwa_ukf_base_test`): scalar `MaybeNan<f64>` kernels (`lower_factor_base` with proved `lower_tri` upper-triangle zero-fill invariant, `rank_update_lower_base`, `cross_correlation_base`, `whiten_base`, `sigma_point_root_base`, `ukf12_step_base`) + **10 mechanized rational algebraic theorems** in `SfwaUkfTheorems.antt`.
  - `//sfwa_ukf/opt:sfwa_ukf_opt` (`sfwa_ukf_opt_test`): lane-exact AVX2 `f64x4` primitives (`hh_dot_step_f64x4`, `hh_sub_step_f64x4`, `givens_step_f64x4`, `hyp_step_f64x4`), row-major panel Householder QR (`lower_factor_rm{6,12,16}_opt`), lazy-head-norm Cholesky updates, zero-alloc AVX2 `ukf12_step_opt` (`0` `ud2`, `45–1432` `%ymm` instructions).
  - `//sfwa_ukf:sfwa_ukf_bridge` + `libsfwa_ukf_rattle.so` (`rattle_join(o3 = True, whole_program = True)`, `-fuse-ld=bfd`, explicit `(ptr, len)` C ABI).
- **Planted-Bug Rejections:** `base::lower_factor_base` (upper-triangle write violating `lower_tri`) and `opt::hh_sub_step_f64x4` (`w - prod -> w + prod`) both rejected by `bazel test` and cleanly restored.
- **Stage 5 & 6 Parity & Backport (`dsp_flow/sfwa_ukf/gedk_app/`):**
  - `SFWA_UKF_RATTLE=rust|base|opt|all` verified (`0 ULP` on all 5 QR/Cholesky goldens, `1.78e-14` / `2.31e-14` on 200-step trajectory, `0` NaN/Inf, `0` warnings in `sfwa_ukf_gedk`, **`0` `unsafe`** in `src/dsp.rs`).
- **15-Round Pinned CPU-0 3-Way Benchmark (`dsp_flow/sfwa_ukf/bench/{run_3way.py,timings.csv,run.json}`, seed `20261221`):**
  - `qr_37x12`: `2.05` → `1.02` (**`2.01×`**) → `1.38` µs (**`1.49×`**, `65.1%` capture)
  - `qr_49x16`: `4.66` → `1.97` (**`2.37×`**) → `2.70` µs (**`1.73×`**, `72.9%` capture)
  - `rank_up_12x6`: `1.11` → `0.82` (**`1.35×`**) → `0.97` µs (**`1.14×`**, `48.3%` capture)
  - `rank_down_12x6`: `0.85` → `0.80` (**`1.06×`**) → `0.71` µs (**`1.20×`**, `280.0%` capture)
  - `ukf12_200steps`: `1001.76` → `254.37` (**`3.94×`**) → `290.42` µs (**`3.45×`**, `95.2%` capture)
  - **`end_to_end_sum`**: `1010.50` → `258.99` (**`3.90×`**) → `296.17` µs (**`3.41×`**, `95.1%` capture)
  - Remaining Bucket-B gap (`258.99` vs `296.17 µs`): explicit 256-bit AVX2 `f64x4` `%ymm` (`vsqrtpd`, 4 lanes vs SSE2 2 lanes) + proof-discharged bounds-check elision (`0 ud2`).
- **Verification Gate:** `./dsp_flow/sfwa_ukf/check` → exit `0` (`ALL SFWA_UKF CHECKS PASSED`).
