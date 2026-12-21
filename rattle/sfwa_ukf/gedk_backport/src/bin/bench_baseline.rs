use sfwa_ukf_gedk::dsp::{SquareRootUkf12, lower_factor, rank_update_lower};
use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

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

fn bench_us<F: FnMut()>(warmup: usize, trials: usize, iters: usize, mut f: F) -> f64 {
    for _ in 0..warmup {
        f();
    }
    let mut samples = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        samples.push(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[samples.len() / 2]
}

fn main() {
    let a37 = read_f64("inputs/qr_37x12.bin");
    let a49 = read_f64("inputs/qr_49x16.bin");
    let l12_init = read_f64("golden/qr_37x12_L.bin");
    let l12_up_init = read_f64("golden/rank_up_12x12.bin");
    let v12 = read_f64("inputs/rank_v_12x6.bin");
    let meas = read_f64("inputs/ukf12_meas_200x6.bin");

    let mut l12 = vec![0.0f64; 144];
    let t_qr37 = bench_us(20, 11, 500, || {
        lower_factor(black_box(&a37), 37, 12, &mut l12);
        black_box(&l12);
    });

    let mut l16 = vec![0.0f64; 256];
    let t_qr49 = bench_us(20, 11, 300, || {
        lower_factor(black_box(&a49), 49, 16, &mut l16);
        black_box(&l16);
    });

    let mut lu = l12_init.clone();
    let t_rk_up = bench_us(20, 11, 500, || {
        lu.copy_from_slice(&l12_init);
        let rc = rank_update_lower(&mut lu, 12, black_box(&v12), 6, 1.0);
        black_box((rc, &lu));
    });

    let mut ld = l12_up_init.clone();
    let t_rk_dn = bench_us(20, 11, 500, || {
        ld.copy_from_slice(&l12_up_init);
        let rc = rank_update_lower(&mut ld, 12, black_box(&v12), 6, -1.0);
        black_box((rc, &ld));
    });

    let t_ukf200 = bench_us(5, 11, 10, || {
        let mut ukf = SquareRootUkf12::new(
            [10.0, -4.0, 2.5, 1.2, 0.8, -0.3, 0.1, -0.2, 0.05, 0.05, -0.04, 0.03],
            0.5,
            0.01,
            0.05,
        );
        for t in 0..200 {
            let mut z = [0.0f64; 6];
            z.copy_from_slice(&meas[t * 6..(t + 1) * 6]);
            ukf.step(0.02, black_box(&z));
        }
        black_box((ukf.state, ukf.root_cov));
    });

    let sum = t_qr37 + t_qr49 + t_rk_up + t_rk_dn + t_ukf200;
    println!("qr_37x12:       {t_qr37:.2} us");
    println!("qr_49x16:       {t_qr49:.2} us");
    println!("rank_up_12x6:   {t_rk_up:.2} us");
    println!("rank_down_12x6: {t_rk_dn:.2} us");
    println!("ukf12_200steps: {t_ukf200:.2} us");
    println!("end_to_end_sum: {sum:.2} us");
}
