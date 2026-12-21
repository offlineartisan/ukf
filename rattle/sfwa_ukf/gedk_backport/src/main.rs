use sfwa_ukf_gedk::dsp::{N_MEAS, N_STATE, SquareRootUkf12};
use sfwa_ukf_gedk::ui::UkfView;

fn main() {
    let view = UkfView::new(N_STATE, N_MEAS);
    let mut ukf = SquareRootUkf12::new(
        [10.0, -4.0, 2.5, 1.2, 0.8, -0.3, 0.1, -0.2, 0.05, 0.05, -0.04, 0.03],
        0.5,
        0.01,
        0.05,
    );
    let ok = ukf.step(0.02, &[11.0, -0.35, 2.5, 1.2, 0.8, -0.3]);
    println!("{} (step_ok={ok}, pos0={:.4})", view.title, ukf.state[0]);
}
