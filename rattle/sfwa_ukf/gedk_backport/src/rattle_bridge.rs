//! Optional FFI bridge to the proved Rattle `sfwa_ukf` kernels.
//!
//! Runtime selection via `SFWA_UKF_RATTLE`:
//! - `rust` (default): pure-Rust Bucket-A backport
//! - `base`: proved scalar Rattle kernels (`sfwa_ukf_base`)
//! - `opt` | `all`: proved AVX2 `f64x4` SIMD Rattle kernels (`sfwa_ukf_opt`)

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RattleMode {
    Rust,
    Base,
    Opt,
}

#[inline]
pub fn current_mode() -> RattleMode {
    static MODE: OnceLock<RattleMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("SFWA_UKF_RATTLE")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("base") => RattleMode::Base,
            Some("opt") | Some("all") => RattleMode::Opt,
            _ => RattleMode::Rust,
        }
    })
}

unsafe extern "C" {
    fn sfwa_ukf_rattle_lower_factor_base(
        a_ptr: *const f64,
        a_len: usize,
        m: usize,
        n: usize,
        factor_ptr: *mut f64,
        factor_len: usize,
    );

    fn sfwa_ukf_rattle_rank_update_lower_base(
        factor_ptr: *mut f64,
        factor_len: usize,
        n: usize,
        vectors_ptr: *const f64,
        vectors_len: usize,
        kcols: usize,
        weight: f64,
    ) -> isize;

    fn sfwa_ukf_rattle_whiten_base(
        cross_ptr: *mut f64,
        cross_len: usize,
        n: usize,
        innovation_ptr: *mut f64,
        innovation_len: usize,
        m: usize,
        innovation_root_ptr: *const f64,
        innovation_root_len: usize,
    ) -> u32;

    fn sfwa_ukf_rattle_ukf12_step_base(
        dt: f64,
        z_ptr: *const f64,
        z_len: usize,
        state_ptr: *mut f64,
        state_len: usize,
        root_cov_ptr: *mut f64,
        root_cov_len: usize,
        proc_noise_root_ptr: *const f64,
        proc_noise_root_len: usize,
        meas_noise_root_ptr: *const f64,
        meas_noise_root_len: usize,
    ) -> u32;

    fn sfwa_ukf_rattle_lower_factor_opt(
        a_ptr: *const f64,
        a_len: usize,
        m: usize,
        n: usize,
        factor_ptr: *mut f64,
        factor_len: usize,
    );

    fn sfwa_ukf_rattle_rank_update_lower_opt(
        factor_ptr: *mut f64,
        factor_len: usize,
        n: usize,
        vectors_ptr: *const f64,
        vectors_len: usize,
        kcols: usize,
        weight: f64,
    ) -> isize;

    fn sfwa_ukf_rattle_ukf12_step_opt(
        dt: f64,
        z_ptr: *const f64,
        z_len: usize,
        state_ptr: *mut f64,
        state_len: usize,
        root_cov_ptr: *mut f64,
        root_cov_len: usize,
        proc_noise_root_ptr: *const f64,
        proc_noise_root_len: usize,
        meas_noise_root_ptr: *const f64,
        meas_noise_root_len: usize,
    ) -> u32;
}

#[inline]
pub fn lower_factor_rattle(mode: RattleMode, a: &[f64], m: usize, n: usize, factor: &mut [f64]) {
    unsafe {
        match mode {
            RattleMode::Base => sfwa_ukf_rattle_lower_factor_base(
                a.as_ptr(),
                a.len(),
                m,
                n,
                factor.as_mut_ptr(),
                factor.len(),
            ),
            RattleMode::Opt => sfwa_ukf_rattle_lower_factor_opt(
                a.as_ptr(),
                a.len(),
                m,
                n,
                factor.as_mut_ptr(),
                factor.len(),
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[inline]
pub fn rank_update_lower_rattle(
    mode: RattleMode,
    factor: &mut [f64],
    n: usize,
    vectors: &[f64],
    kcols: usize,
    weight: f64,
) -> isize {
    unsafe {
        match mode {
            RattleMode::Base => sfwa_ukf_rattle_rank_update_lower_base(
                factor.as_mut_ptr(),
                factor.len(),
                n,
                vectors.as_ptr(),
                vectors.len(),
                kcols,
                weight,
            ),
            RattleMode::Opt => sfwa_ukf_rattle_rank_update_lower_opt(
                factor.as_mut_ptr(),
                factor.len(),
                n,
                vectors.as_ptr(),
                vectors.len(),
                kcols,
                weight,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[inline]
pub fn whiten_rattle_base(
    cross: &mut [f64],
    n: usize,
    innovation: &mut [f64],
    m: usize,
    innovation_root: &[f64],
) -> bool {
    let rc = unsafe {
        sfwa_ukf_rattle_whiten_base(
            cross.as_mut_ptr(),
            cross.len(),
            n,
            innovation.as_mut_ptr(),
            innovation.len(),
            m,
            innovation_root.as_ptr(),
            innovation_root.len(),
        )
    };
    rc != 0
}

#[inline]
pub fn ukf12_step_rattle(
    mode: RattleMode,
    dt: f64,
    z: &[f64; 6],
    state: &mut [f64; 12],
    root_cov: &mut [f64; 144],
    proc_noise_root: &[f64; 144],
    meas_noise_root: &[f64; 36],
) -> bool {
    let rc = unsafe {
        match mode {
            RattleMode::Base => sfwa_ukf_rattle_ukf12_step_base(
                dt,
                z.as_ptr(),
                z.len(),
                state.as_mut_ptr(),
                state.len(),
                root_cov.as_mut_ptr(),
                root_cov.len(),
                proc_noise_root.as_ptr(),
                proc_noise_root.len(),
                meas_noise_root.as_ptr(),
                meas_noise_root.len(),
            ),
            RattleMode::Opt => sfwa_ukf_rattle_ukf12_step_opt(
                dt,
                z.as_ptr(),
                z.len(),
                state.as_mut_ptr(),
                state.len(),
                root_cov.as_mut_ptr(),
                root_cov.len(),
                proc_noise_root.as_ptr(),
                proc_noise_root.len(),
                meas_noise_root.as_ptr(),
                meas_noise_root.len(),
            ),
            RattleMode::Rust => unreachable!(),
        }
    };
    rc != 0
}
