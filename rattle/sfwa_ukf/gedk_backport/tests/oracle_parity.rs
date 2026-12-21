use sfwa_ukf_gedk::dsp::{
    N_MEAS, N_STATE, SquareRootUkf12, lower_factor, rank_update_lower,
};
use sfwa_ukf_gedk::ui::UkfView;
use std::fs;
use std::path::PathBuf;

fn oracle_path(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../oracle")
        .join(rel)
}

fn read_f64(rel: &str) -> Vec<f64> {
    let b = fs::read(oracle_path(rel)).expect("read oracle");
    b.chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn ulp_diff_f64(a: f64, b: f64) -> u64 {
    if a == b {
        return 0;
    }
    let ua = a.to_bits() as i64;
    let ub = b.to_bits() as i64;
    let oa = if ua < 0 { i64::MIN - ua } else { ua };
    let ob = if ub < 0 { i64::MIN - ub } else { ub };
    oa.wrapping_sub(ob).unsigned_abs()
}

fn check_f64(
    label: &str,
    got: &[f64],
    gold: &[f64],
    max_allowed_abs: f64,
    max_allowed_ulp: Option<u64>,
) {
    assert_eq!(got.len(), gold.len(), "{label} len mismatch");
    let mut max_abs = 0.0f64;
    let mut max_ulp = 0u64;
    for (i, (&a, &b)) in got.iter().zip(gold.iter()).enumerate() {
        assert!(a.is_finite(), "{label}[{i}] non-finite: {a}");
        let d = (a - b).abs();
        max_abs = max_abs.max(d);
        max_ulp = max_ulp.max(ulp_diff_f64(a, b));
    }
    println!("{label}: max_abs={max_abs:.3e}, max_ulp={max_ulp}");
    assert!(
        max_abs <= max_allowed_abs,
        "{label} exceeded tolerance: max_abs={max_abs:.3e} > {max_allowed_abs:.3e} (max_ulp={max_ulp})"
    );
    if let Some(ulp_lim) = max_allowed_ulp {
        assert!(
            max_ulp <= ulp_lim,
            "{label} exceeded ULP tolerance: max_ulp={max_ulp} > {ulp_lim}"
        );
    }
}

#[test]
fn test_gedk_ui_anchor() {
    let v = UkfView::new(N_STATE, N_MEAS);
    assert!(v.title.contains("n=12"));
}

#[test]
fn test_qr_and_rank_updates_parity() {
    let a37 = read_f64("inputs/qr_37x12.bin");
    let gold_l12 = read_f64("golden/qr_37x12_L.bin");
    let mut l12 = vec![0.0f64; 12 * 12];
    lower_factor(&a37, 37, 12, &mut l12);
    check_f64("qr_37x12_L", &l12, &gold_l12, 0.0, Some(0));

    let a49 = read_f64("inputs/qr_49x16.bin");
    let gold_l16 = read_f64("golden/qr_49x16_L.bin");
    let mut l16 = vec![0.0f64; 16 * 16];
    lower_factor(&a49, 49, 16, &mut l16);
    check_f64("qr_49x16_L", &l16, &gold_l16, 0.0, Some(0));

    let v12 = read_f64("inputs/rank_v_12x6.bin");
    let mut l12_up = gold_l12.clone();
    assert_eq!(rank_update_lower(&mut l12_up, 12, &v12, 6, 1.0), -1);
    check_f64(
        "rank_up_12x12",
        &l12_up,
        &read_f64("golden/rank_up_12x12.bin"),
        0.0,
        Some(0),
    );

    let mut l12_dn = l12_up.clone();
    assert_eq!(rank_update_lower(&mut l12_dn, 12, &v12, 6, -1.0), -1);
    check_f64(
        "rank_down_12x12",
        &l12_dn,
        &read_f64("golden/rank_down_12x12.bin"),
        0.0,
        Some(0),
    );

    let z = vec![0.0f64; 12 * 12];
    let mut zl = vec![0.0f64; 12 * 12];
    lower_factor(&z, 12, 12, &mut zl);
    check_f64(
        "edge_zero_qr_12x12",
        &zl,
        &read_f64("golden/edge_zero_qr_12x12.bin"),
        0.0,
        Some(0),
    );
}

#[test]
fn test_ukf12_200steps_parity() {
    let meas = read_f64("inputs/ukf12_meas_200x6.bin");
    let gold_traj = read_f64("golden/ukf12_traj_200x12.bin");
    let gold_root = read_f64("golden/ukf12_final_root_12x12.bin");

    let mut ukf = SquareRootUkf12::new(
        [10.0, -4.0, 2.5, 1.2, 0.8, -0.3, 0.1, -0.2, 0.05, 0.05, -0.04, 0.03],
        0.5,
        0.01,
        0.05,
    );
    let mut traj = Vec::with_capacity(200 * 12);
    for t in 0..200 {
        let mut z = [0.0f64; 6];
        z.copy_from_slice(&meas[t * 6..(t + 1) * 6]);
        assert!(ukf.step(0.02, &z), "step failed at {t}");
        traj.extend_from_slice(&ukf.state);
    }
    check_f64("ukf12_traj_200x12", &traj, &gold_traj, 1e-12, None);
    check_f64("ukf12_final_root_12x12", &ukf.root_cov, &gold_root, 1e-12, None);
    // Strict lower-triangular + nonnegative diagonal invariant
    for c in 0..12 {
        assert!(ukf.root_cov[c * 12 + c] >= 0.0);
        for r in 0..c {
            assert_eq!(ukf.root_cov[c * 12 + r], 0.0);
        }
    }
}
