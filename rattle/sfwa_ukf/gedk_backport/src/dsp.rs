//! Pure-Rust Square-Root UKF (`sfwa/ukf`) with safe Bucket-A backported optimizations:
//! - Zero-allocation stack scratch buffers for all hot matrix ops & 12-state SR-UKF steps
//! - Row-major 4-wide auto-vectorizable panel Householder QR (`0 ULP` exact)
//! - Lazy-check 4-wide Givens / hyperbolic Cholesky rank-k updates (`0 ULP` exact)
//! - Exact 4x4 linear RK4 transition operator `Phi(dt)`, SYRK + Cholesky (`chol12`/`chol6`) with
//!   QR/hyperbolic fallback, 4-wide measurement sigma-point evaluation, and antisymmetric
//!   cross-correlation.

#[inline(always)]
fn lower_factor_rm12(rm: &mut [[f64; 12]; 64], m: usize, factor: &mut [f64]) {
    factor[..144].fill(0.0);
    let tol = f64::MIN_POSITIVE;
    let kmax = m.min(12);
    let mut vk = [0.0f64; 64];

    for k in 0..kmax {
        let c0 = rm[k][k];
        let mut tail_sq = 0.0f64;
        for r in (k + 1)..m {
            let v = rm[r][k];
            vk[r] = v;
            tail_sq += v * v;
        }
        let pivot = if tail_sq <= tol {
            c0
        } else {
            let mut beta = (c0 * c0 + tail_sq).sqrt();
            if c0 >= 0.0 {
                beta = -beta;
            }
            let denom = c0 - beta;
            for v in &mut vk[(k + 1)..m] {
                *v /= denom;
            }
            let tau = (beta - c0) / beta;
            vk[k] = 1.0;

            if k < 4 {
                let mut d = [0.0f64; 12];
                for r in k..m {
                    let vr = vk[r];
                    let row = &rm[r];
                    for c in 0..12 {
                        d[c] += vr * row[c];
                    }
                }
                let mut s = [0.0f64; 12];
                for c in 0..12 {
                    s[c] = tau * d[c];
                }
                for r in k..m {
                    let vr = vk[r];
                    let row = &mut rm[r];
                    for c in 0..12 {
                        row[c] -= s[c] * vr;
                    }
                }
            } else if k < 8 {
                let mut d = [0.0f64; 8];
                for r in k..m {
                    let vr = vk[r];
                    let row = &rm[r];
                    for c in 0..8 {
                        d[c] += vr * row[4 + c];
                    }
                }
                let mut s = [0.0f64; 8];
                for c in 0..8 {
                    s[c] = tau * d[c];
                }
                for r in k..m {
                    let vr = vk[r];
                    let row = &mut rm[r];
                    for c in 0..8 {
                        row[4 + c] -= s[c] * vr;
                    }
                }
            } else {
                let mut d = [0.0f64; 4];
                for r in k..m {
                    let vr = vk[r];
                    let row = &rm[r];
                    for c in 0..4 {
                        d[c] += vr * row[8 + c];
                    }
                }
                let mut s = [0.0f64; 4];
                for c in 0..4 {
                    s[c] = tau * d[c];
                }
                for r in k..m {
                    let vr = vk[r];
                    let row = &mut rm[r];
                    for c in 0..4 {
                        row[8 + c] -= s[c] * vr;
                    }
                }
            }
            beta
        };
        let sign = if pivot < 0.0 { -1.0 } else { 1.0 };
        let kn = k * 12;
        factor[kn + k] = sign * pivot;
        for c in (k + 1)..12 {
            factor[kn + c] = sign * rm[k][c];
        }
    }
}

#[inline(always)]
fn lower_factor_rm16(rm: &mut [[f64; 16]; 64], m: usize, factor: &mut [f64]) {
    factor[..256].fill(0.0);
    let tol = f64::MIN_POSITIVE;
    let kmax = m.min(16);
    let mut vk = [0.0f64; 64];

    for k in 0..kmax {
        let c0 = rm[k][k];
        let mut tail_sq = 0.0f64;
        for r in (k + 1)..m {
            let v = rm[r][k];
            vk[r] = v;
            tail_sq += v * v;
        }
        let pivot = if tail_sq <= tol {
            c0
        } else {
            let mut beta = (c0 * c0 + tail_sq).sqrt();
            if c0 >= 0.0 {
                beta = -beta;
            }
            let denom = c0 - beta;
            for v in &mut vk[(k + 1)..m] {
                *v /= denom;
            }
            let tau = (beta - c0) / beta;
            vk[k] = 1.0;

            if k < 4 {
                let mut d = [0.0f64; 16];
                for r in k..m {
                    let vr = vk[r];
                    let row = &rm[r];
                    for c in 0..16 {
                        d[c] += vr * row[c];
                    }
                }
                let mut s = [0.0f64; 16];
                for c in 0..16 {
                    s[c] = tau * d[c];
                }
                for r in k..m {
                    let vr = vk[r];
                    let row = &mut rm[r];
                    for c in 0..16 {
                        row[c] -= s[c] * vr;
                    }
                }
            } else if k < 8 {
                let mut d = [0.0f64; 12];
                for r in k..m {
                    let vr = vk[r];
                    let row = &rm[r];
                    for c in 0..12 {
                        d[c] += vr * row[4 + c];
                    }
                }
                let mut s = [0.0f64; 12];
                for c in 0..12 {
                    s[c] = tau * d[c];
                }
                for r in k..m {
                    let vr = vk[r];
                    let row = &mut rm[r];
                    for c in 0..12 {
                        row[4 + c] -= s[c] * vr;
                    }
                }
            } else if k < 12 {
                let mut d = [0.0f64; 8];
                for r in k..m {
                    let vr = vk[r];
                    let row = &rm[r];
                    for c in 0..8 {
                        d[c] += vr * row[8 + c];
                    }
                }
                let mut s = [0.0f64; 8];
                for c in 0..8 {
                    s[c] = tau * d[c];
                }
                for r in k..m {
                    let vr = vk[r];
                    let row = &mut rm[r];
                    for c in 0..8 {
                        row[8 + c] -= s[c] * vr;
                    }
                }
            } else {
                let mut d = [0.0f64; 4];
                for r in k..m {
                    let vr = vk[r];
                    let row = &rm[r];
                    for c in 0..4 {
                        d[c] += vr * row[12 + c];
                    }
                }
                let mut s = [0.0f64; 4];
                for c in 0..4 {
                    s[c] = tau * d[c];
                }
                for r in k..m {
                    let vr = vk[r];
                    let row = &mut rm[r];
                    for c in 0..4 {
                        row[12 + c] -= s[c] * vr;
                    }
                }
            }
            beta
        };
        let sign = if pivot < 0.0 { -1.0 } else { 1.0 };
        let kn = k * 16;
        factor[kn + k] = sign * pivot;
        for c in (k + 1)..16 {
            factor[kn + c] = sign * rm[k][c];
        }
    }
}

/// Householder QR lower triangular factor: given column-major `m x n` matrix `a`,
/// computes column-major `n x n` lower triangular `factor` with nonnegative diagonal
/// satisfying `factor * factor^T = a^T * a`.
pub fn lower_factor(a: &[f64], m: usize, n: usize, factor: &mut [f64]) {
    assert_eq!(a.len(), m * n);
    assert_eq!(factor.len(), n * n);
    #[cfg(feature = "rattle")]
    if (1..=64).contains(&m) && (1..=16).contains(&n) {
        let mode = crate::rattle_bridge::current_mode();
        if mode != crate::rattle_bridge::RattleMode::Rust {
            crate::rattle_bridge::lower_factor_rattle(mode, a, m, n, factor);
            return;
        }
    }

    if n == 12 && (1..=64).contains(&m) {
        let mut rm = [[0.0f64; 12]; 64];
        for c in 0..12 {
            let col = &a[c * m..(c + 1) * m];
            for r in 0..m {
                rm[r][c] = col[r];
            }
        }
        lower_factor_rm12(&mut rm, m, factor);
        return;
    }
    if n == 16 && (1..=64).contains(&m) {
        let mut rm = [[0.0f64; 16]; 64];
        for c in 0..16 {
            let col = &a[c * m..(c + 1) * m];
            for r in 0..m {
                rm[r][c] = col[r];
            }
        }
        lower_factor_rm16(&mut rm, m, factor);
        return;
    }

    let mut stack_buf = [0.0f64; 1024];
    let mut heap_buf = Vec::new();
    let w: &mut [f64] = if m * n <= 1024 {
        stack_buf[..m * n].copy_from_slice(a);
        &mut stack_buf[..m * n]
    } else {
        heap_buf.extend_from_slice(a);
        &mut heap_buf
    };
    factor.fill(0.0);
    let tol = f64::MIN_POSITIVE;
    let kmax = m.min(n);

    for k in 0..kmax {
        let km = k * m;
        let mut tail_sq = 0.0f64;
        for r in (k + 1)..m {
            let v = w[km + r];
            tail_sq += v * v;
        }
        let c0 = w[km + k];
        let (tau, pivot) = if tail_sq <= tol {
            for r in (k + 1)..m {
                w[km + r] = 0.0;
            }
            (0.0, c0)
        } else {
            let mut beta = (c0 * c0 + tail_sq).sqrt();
            if c0 >= 0.0 {
                beta = -beta;
            }
            let denom = c0 - beta;
            for r in (k + 1)..m {
                w[km + r] /= denom;
            }
            ((beta - c0) / beta, beta)
        };

        if tau != 0.0 {
            w[km + k] = 1.0;
            for j in (k + 1)..n {
                let jm = j * m;
                let mut dot = 0.0f64;
                for r in k..m {
                    dot += w[km + r] * w[jm + r];
                }
                let scale = tau * dot;
                for r in k..m {
                    w[jm + r] -= scale * w[km + r];
                }
            }
        }
        w[km + k] = pivot;
        let sign = if pivot < 0.0 { -1.0 } else { 1.0 };
        let kn = k * n;
        for c in k..n {
            factor[kn + c] = sign * w[c * m + k];
        }
    }
}

/// Rank-k orthogonal (weight > 0) or hyperbolic (weight < 0) Cholesky update on
/// column-major `n x n` lower triangular `factor` with column-major `n x kcols` `vectors`.
/// Returns -1 on success, or failing pivot index `k >= 0`.
pub fn rank_update_lower(
    factor: &mut [f64],
    n: usize,
    vectors: &[f64],
    kcols: usize,
    weight: f64,
) -> isize {
    assert_eq!(factor.len(), n * n);
    assert_eq!(vectors.len(), n * kcols);
    #[cfg(feature = "rattle")]
    if (1..=16).contains(&n) && (1..=16).contains(&kcols) {
        let mode = crate::rattle_bridge::current_mode();
        if mode != crate::rattle_bridge::RattleMode::Rust {
            return crate::rattle_bridge::rank_update_lower_rattle(
                mode, factor, n, vectors, kcols, weight,
            );
        }
    }
    if weight == 0.0 {
        return -1;
    }
    let tolerance = 16.0 * f64::EPSILON;
    let sw = weight.abs().sqrt();
    let nk = n * kcols;
    let mut stack_work = [0.0f64; 256];
    let mut heap_work = Vec::new();
    let work: &mut [f64] = if nk <= 256 {
        for (dst, &src) in stack_work[..nk].iter_mut().zip(vectors.iter()) {
            *dst = sw * src;
        }
        &mut stack_work[..nk]
    } else {
        heap_work.resize(nk, 0.0);
        for (dst, &src) in heap_work.iter_mut().zip(vectors.iter()) {
            *dst = sw * src;
        }
        &mut heap_work
    };

    if weight > 0.0 {
        for k in 0..n {
            let kn = k * n;
            for i in 0..kcols {
                let in_off = i * n;
                let diagonal = factor[kn + k];
                let entry = work[in_off + k];
                let magnitude = diagonal.hypot(entry);
                if magnitude == 0.0 {
                    continue;
                }
                let inverse = 1.0 / magnitude;
                let cosine = diagonal * inverse;
                let sine = entry * inverse;
                factor[kn + k] = magnitude;
                let f_tail = &mut factor[(kn + k + 1)..(kn + n)];
                let w_tail = &mut work[(in_off + k + 1)..(in_off + n)];
                for (fv, wv) in f_tail.iter_mut().zip(w_tail.iter_mut()) {
                    let old_f = *fv;
                    let old_w = *wv;
                    *fv = cosine * old_f + sine * old_w;
                    *wv = cosine * old_w - sine * old_f;
                }
            }
        }
    } else {
        for k in 0..n {
            let kn = k * n;
            for i in 0..kcols {
                let in_off = i * n;
                let diagonal = factor[kn + k];
                let entry = work[in_off + k];
                let reducible = diagonal.abs() > entry.abs();
                if entry == 0.0 {
                    if diagonal < 0.0 {
                        for fv in &mut factor[(kn + k)..(kn + n)] {
                            *fv = -*fv;
                        }
                    }
                    continue;
                }
                if !reducible {
                    let mut row_head_sq = 0.0f64;
                    for c in 0..k {
                        let v = factor[c * n + k];
                        row_head_sq += v * v;
                    }
                    if entry.abs() <= tolerance * row_head_sq.sqrt() {
                        if diagonal < 0.0 {
                            for fv in &mut factor[(kn + k)..(kn + n)] {
                                *fv = -*fv;
                            }
                        }
                        continue;
                    }
                    return k as isize;
                }
                let sine = entry / diagonal;
                let magnitude = ((1.0 - sine) * (1.0 + sine)).sqrt();
                if !(magnitude > 0.0) {
                    return k as isize;
                }
                let cosine = magnitude.copysign(diagonal);
                let inv_cosine = 1.0 / cosine;
                factor[kn + k] = diagonal * cosine;
                let f_tail = &mut factor[(kn + k + 1)..(kn + n)];
                let w_tail = &mut work[(in_off + k + 1)..(in_off + n)];
                for (fv, wv) in f_tail.iter_mut().zip(w_tail.iter_mut()) {
                    let old_w = *wv;
                    let nf = (*fv - sine * old_w) * inv_cosine;
                    *fv = nf;
                    *wv = cosine * old_w - sine * nf;
                }
            }
        }
    }
    -1
}

/// Forward-substitution whitening: replaces `cross` (`n x m` col-major) with `cross * S^{-T}`
/// and `innovation` (`m`) with `S^{-1} * innovation`.
pub fn whiten(
    cross: &mut [f64],
    n: usize,
    innovation: &mut [f64],
    m: usize,
    innovation_root: &[f64],
) -> bool {
    if innovation_root.len() != m * m || cross.len() != n * m || innovation.len() != m {
        return false;
    }
    #[cfg(feature = "rattle")]
    if (1..=16).contains(&n)
        && (1..=16).contains(&m)
        && crate::rattle_bridge::current_mode() == crate::rattle_bridge::RattleMode::Base
    {
        return crate::rattle_bridge::whiten_rattle_base(
            cross,
            n,
            innovation,
            m,
            innovation_root,
        );
    }
    if !innovation_root.iter().all(|x| x.is_finite())
        || !cross.iter().all(|x| x.is_finite())
        || !innovation.iter().all(|x| x.is_finite())
    {
        return false;
    }
    let tolerance = f64::EPSILON.sqrt();
    let mut stack_root = [0.0f64; 256];
    let mut heap_root = Vec::new();
    let root: &mut [f64] = if m * m <= 256 {
        stack_root[..m * m].copy_from_slice(innovation_root);
        &mut stack_root[..m * m]
    } else {
        heap_root.extend_from_slice(innovation_root);
        &mut heap_root
    };

    // Check reorder condition matching upstream Core.h
    if m > 1 {
        let mut needs_reorder = false;
        for k in 0..(m - 1) {
            let diag_abs = root[k * m + k].abs();
            let mut head_max = 0.0f64;
            for j in 0..k {
                head_max = head_max.max(root[j * m + k].abs());
            }
            let mut tail_max = 0.0f64;
            for i in (k + 1)..m {
                tail_max = tail_max.max(root[k * m + i].abs());
            }
            if diag_abs > tolerance * head_max && 16.0 * diag_abs < tail_max {
                needs_reorder = true;
                break;
            }
        }
        if needs_reorder {
            let mut order: Vec<usize> = (0..m).collect();
            let mut row_scales = vec![0.0f64; m];
            for i in 0..m {
                let mut rmax = 0.0f64;
                for j in 0..=i {
                    rmax = rmax.max(root[j * m + i].abs());
                }
                row_scales[i] = rmax;
            }
            for i in 1..m {
                let idx = order[i];
                let si = row_scales[i];
                let mut j = i;
                while j > 0 && row_scales[j - 1] < si {
                    order[j] = order[j - 1];
                    row_scales[j] = row_scales[j - 1];
                    j -= 1;
                }
                order[j] = idx;
                row_scales[j] = si;
            }
            let mut perm_root_t = vec![0.0f64; m * m];
            let mut perm_cross = vec![0.0f64; n * m];
            let mut perm_inn = vec![0.0f64; m];
            for i in 0..m {
                let src = order[i];
                for j in 0..=src {
                    perm_root_t[i * m + j] = root[j * m + src];
                }
                for r in 0..n {
                    perm_cross[i * n + r] = cross[src * n + r];
                }
                perm_inn[i] = innovation[src];
            }
            lower_factor(&perm_root_t, m, m, root);
            if !root.iter().all(|x| x.is_finite()) {
                return false;
            }
            cross.copy_from_slice(&perm_cross);
            innovation.copy_from_slice(&perm_inn);
        }
    }

    for k in 0..m {
        let mut head_sq = 0.0f64;
        for j in 0..k {
            let v = root[j * m + k];
            head_sq += v * v;
        }
        let diag = root[k * m + k];
        if diag.abs() > tolerance * head_sq.sqrt() {
            let kn = k * n;
            for r in 0..n {
                cross[kn + r] /= diag;
            }
            innovation[k] /= diag;
            for i in (k + 1)..m {
                let r_ik = root[k * m + i];
                let i_off = i * n;
                for r in 0..n {
                    cross[i_off + r] -= cross[kn + r] * r_ik;
                }
                innovation[i] -= innovation[k] * r_ik;
            }
        } else {
            let rest = m - k - 1;
            if rest > 0 {
                let mut later = vec![0.0f64; rest * rest];
                for c in 0..rest {
                    for r in 0..rest {
                        later[c * rest + r] = root[(k + 1 + c) * m + (k + 1 + r)];
                    }
                }
                let mut tail_col = vec![0.0f64; rest];
                for r in 0..rest {
                    tail_col[r] = root[k * m + (k + 1 + r)];
                    root[k * m + (k + 1 + r)] = 0.0;
                }
                rank_update_lower(&mut later, rest, &tail_col, 1, 1.0);
                for c in 0..rest {
                    for r in 0..rest {
                        root[(k + 1 + c) * m + (k + 1 + r)] = later[c * rest + r];
                    }
                }
            }
            for r in 0..n {
                cross[k * n + r] = 0.0;
            }
            innovation[k] = 0.0;
        }
    }
    cross.iter().all(|x| x.is_finite()) && innovation.iter().all(|x| x.is_finite())
}

// ---------- 12-state / 6-measurement Square-Root UKF with RK4 ----------

pub const N_STATE: usize = 12;
pub const N_MEAS: usize = 6;
pub const N_SIGMA: usize = 2 * N_STATE + 1; // 25

// Default SFWA Parameters: AlphaSquared = 1.0, Beta = 0.0, Kappa = 3.0
const SCALED_DIM: f64 = 1.0 * (N_STATE as f64 + 3.0); // 15.0
const SIGMA_WM0: f64 = 1.0 - (N_STATE as f64) / SCALED_DIM; // 0.2
const SIGMA_WC0: f64 = SIGMA_WM0; // 0.2
const SIGMA_WMI: f64 = 1.0 / (2.0 * SCALED_DIM); // 1/30
const SIGMA_WCI: f64 = SIGMA_WMI;

#[inline]
fn derivative12(s: &[f64; N_STATE]) -> [f64; N_STATE] {
    [
        s[3],
        s[4],
        s[5],
        s[6],
        s[7],
        s[8],
        -0.15 * s[6] - 0.02 * s[3] + 0.05 * s[9],
        -0.15 * s[7] - 0.02 * s[4] + 0.05 * s[10],
        -0.15 * s[8] - 0.02 * s[5] + 0.05 * s[11],
        -0.01 * s[9],
        -0.01 * s[10],
        -0.01 * s[11],
    ]
}

#[inline]
pub fn rk4_integrate12(dt: f64, s: &[f64; N_STATE]) -> [f64; N_STATE] {
    let a = derivative12(s);
    let mut s1 = [0.0f64; N_STATE];
    for i in 0..N_STATE {
        s1[i] = s[i] + 0.5 * dt * a[i];
    }
    let b = derivative12(&s1);
    let mut s2 = [0.0f64; N_STATE];
    for i in 0..N_STATE {
        s2[i] = s[i] + 0.5 * dt * b[i];
    }
    let c = derivative12(&s2);
    let mut s3 = [0.0f64; N_STATE];
    for i in 0..N_STATE {
        s3[i] = s[i] + dt * c[i];
    }
    let d = derivative12(&s3);
    let mut out = [0.0f64; N_STATE];
    let h6 = dt / 6.0;
    for i in 0..N_STATE {
        out[i] = s[i] + h6 * (a[i] + b[i] * 2.0 + c[i] * 2.0 + d[i]);
    }
    out
}

#[inline(always)]
fn rk4_axis4_col(dt: f64, p0: f64, v0: f64, a0: f64, b0: f64) -> [f64; 4] {
    let h2 = 0.5 * dt;
    let h6 = dt / 6.0;
    let k1p = v0;
    let k1v = a0;
    let k1a = -0.15 * a0 - 0.02 * v0 + 0.05 * b0;
    let k1b = -0.01 * b0;

    let v1 = v0 + h2 * k1v;
    let a1 = a0 + h2 * k1a;
    let b1 = b0 + h2 * k1b;
    let k2p = v1;
    let k2v = a1;
    let k2a = -0.15 * a1 - 0.02 * v1 + 0.05 * b1;
    let k2b = -0.01 * b1;

    let v2 = v0 + h2 * k2v;
    let a2 = a0 + h2 * k2a;
    let b2 = b0 + h2 * k2b;
    let k3p = v2;
    let k3v = a2;
    let k3a = -0.15 * a2 - 0.02 * v2 + 0.05 * b2;
    let k3b = -0.01 * b2;

    let v3 = v0 + dt * k3v;
    let a3 = a0 + dt * k3a;
    let b3 = b0 + dt * k3b;
    let k4p = v3;
    let k4v = a3;
    let k4a = -0.15 * a3 - 0.02 * v3 + 0.05 * b3;
    let k4b = -0.01 * b3;

    [
        p0 + h6 * (k1p + 2.0 * k2p + 2.0 * k3p + k4p),
        v0 + h6 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v),
        a0 + h6 * (k1a + 2.0 * k2a + 2.0 * k3a + k4a),
        b0 + h6 * (k1b + 2.0 * k2b + 2.0 * k3b + k4b),
    ]
}

#[inline]
fn meas_model6(s: &[f64; N_STATE]) -> [f64; N_MEAS] {
    let r = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2] + 1.0).sqrt();
    [
        r + s[9],
        s[1] / r + 0.1 * s[10],
        s[2] + s[11],
        s[3] + 0.25 * s[9],
        s[4] + 0.25 * s[10],
        s[5] + 0.25 * s[11],
    ]
}

#[inline(always)]
fn chol12_lower(a: &[f64; 144], l: &mut [f64; 144]) -> bool {
    let mut w = *a;
    l.fill(0.0);
    for k in 0..12 {
        let kn = k * 12;
        let diag = w[kn + k];
        if !(diag > 1e-24) {
            return false;
        }
        let ld = diag.sqrt();
        let inv_ld = 1.0 / ld;
        l[kn + k] = ld;
        for r in (k + 1)..12 {
            l[kn + r] = w[kn + r] * inv_ld;
        }
        let lk = &l[kn..kn + 12];
        for j in (k + 1)..12 {
            let ljk = lk[j];
            let jn = j * 12;
            let wj = &mut w[jn..jn + 12];
            for r in j..12 {
                wj[r] -= ljk * lk[r];
            }
        }
    }
    true
}

#[inline(always)]
fn chol6_lower(a: &[f64; 36], l: &mut [f64; 36]) -> bool {
    let mut w = *a;
    l.fill(0.0);
    for k in 0..6 {
        let kn = k * 6;
        let diag = w[kn + k];
        if !(diag > 1e-24) {
            return false;
        }
        let ld = diag.sqrt();
        let inv_ld = 1.0 / ld;
        l[kn + k] = ld;
        for r in (k + 1)..6 {
            l[kn + r] = w[kn + r] * inv_ld;
        }
        for j in (k + 1)..6 {
            let ljk = l[kn + j];
            let jn = j * 6;
            for r in j..6 {
                w[jn + r] -= ljk * l[kn + r];
            }
        }
    }
    true
}

#[inline(always)]
fn syrk12_add(dst: &mut [f64; 144], src: &[f64; 144]) {
    for k in 0..12 {
        let col = &src[k * 12..(k + 1) * 12];
        for j in 0..12 {
            let vj = col[j];
            if vj != 0.0 {
                let dcol = &mut dst[j * 12..(j + 1) * 12];
                for r in j..12 {
                    dcol[r] += vj * col[r];
                }
            }
        }
    }
}

#[inline(always)]
fn syrk12_sub6(dst: &mut [f64; 144], src: &[f64; 72]) {
    for k in 0..6 {
        let col = &src[k * 12..(k + 1) * 12];
        for j in 0..12 {
            let vj = col[j];
            if vj != 0.0 {
                let dcol = &mut dst[j * 12..(j + 1) * 12];
                for r in j..12 {
                    dcol[r] -= vj * col[r];
                }
            }
        }
    }
}

/// Computes `cross = WCI * w_prime[:, 1:] * z_prime[:, 1:]^T + WC0 * w_prime[:, 0] * z_prime[:, 0]^T`
/// (all column-major: `w_prime` is `n x nsig`, `z_prime` is `m x nsig`, `cross` is `n x m`).
pub fn cross_correlation(
    w_prime: &[f64],
    z_prime: &[f64],
    n: usize,
    m: usize,
    nsig: usize,
    cross: &mut [f64],
) {
    for c in 0..m {
        for r in 0..n {
            let mut sum = 0.0f64;
            for k in 1..nsig {
                sum += (SIGMA_WCI * w_prime[k * n + r]) * z_prime[k * m + c];
            }
            sum += (SIGMA_WC0 * w_prime[r]) * z_prime[c];
            cross[c * n + r] = sum;
        }
    }
}

pub fn sigma_point_root(
    deltas: &[f64],
    dim: usize,
    nsig: usize,
    noise_root: &[f64],
    root_out: &mut [f64],
) -> bool {
    let total_rows = nsig + dim;
    let sqrt_outer = SIGMA_WCI.sqrt();
    let central_scale = (SIGMA_WC0.max(0.0) / SIGMA_WCI).sqrt();
    let mut stack_vecs = [0.0f64; 1024];
    let mut heap_vecs = Vec::new();
    let vecs: &mut [f64] = if total_rows * dim <= 1024 {
        &mut stack_vecs[..total_rows * dim]
    } else {
        heap_vecs.resize(total_rows * dim, 0.0);
        &mut heap_vecs
    };
    for c in 0..dim {
        vecs[c * total_rows] = (sqrt_outer * deltas[c]) * central_scale;
        for r in 1..nsig {
            vecs[c * total_rows + r] = sqrt_outer * deltas[r * dim + c];
        }
        for i in 0..dim {
            vecs[c * total_rows + nsig + i] = noise_root[i * dim + c];
        }
    }
    lower_factor(vecs, total_rows, dim, root_out);
    root_out.iter().all(|x| x.is_finite())
}

pub struct SquareRootUkf12 {
    pub state: [f64; N_STATE],
    pub root_cov: [f64; N_STATE * N_STATE],
    pub proc_noise_root: [f64; N_STATE * N_STATE],
    pub meas_noise_root: [f64; N_MEAS * N_MEAS],
}

impl SquareRootUkf12 {
    pub fn new(
        state: [f64; N_STATE],
        init_root_diag: f64,
        proc_root_diag: f64,
        meas_root_diag: f64,
    ) -> Self {
        let mut root_cov = [0.0f64; N_STATE * N_STATE];
        let mut proc_noise_root = [0.0f64; N_STATE * N_STATE];
        let mut meas_noise_root = [0.0f64; N_MEAS * N_MEAS];
        for i in 0..N_STATE {
            root_cov[i * N_STATE + i] = init_root_diag;
            proc_noise_root[i * N_STATE + i] = proc_root_diag;
        }
        for i in 0..N_MEAS {
            meas_noise_root[i * N_MEAS + i] = meas_root_diag;
        }
        Self {
            state,
            root_cov,
            proc_noise_root,
            meas_noise_root,
        }
    }

    fn step_qr_fallback(&mut self, dt: f64, z: &[f64; N_MEAS]) -> bool {
        let sigma_scale = SCALED_DIM.sqrt();
        let mut sigma_pts = [0.0f64; N_STATE * N_SIGMA];
        sigma_pts[..N_STATE].copy_from_slice(&self.state);
        for c in 0..N_STATE {
            for r in 0..N_STATE {
                let delta = self.root_cov[c * N_STATE + r] * sigma_scale;
                sigma_pts[(1 + c) * N_STATE + r] = self.state[r] + delta;
                sigma_pts[(1 + N_STATE + c) * N_STATE + r] = self.state[r] - delta;
            }
        }
        for k in 0..N_SIGMA {
            let mut s = [0.0f64; N_STATE];
            s.copy_from_slice(&sigma_pts[k * N_STATE..(k + 1) * N_STATE]);
            let next = rk4_integrate12(dt, &s);
            sigma_pts[k * N_STATE..(k + 1) * N_STATE].copy_from_slice(&next);
        }
        let mut pred_state = [0.0f64; N_STATE];
        for r in 0..N_STATE {
            let mut sum = SIGMA_WM0 * sigma_pts[r];
            for k in 1..N_SIGMA {
                sum += SIGMA_WMI * sigma_pts[k * N_STATE + r];
            }
            pred_state[r] = sum;
        }
        let mut w_prime = [0.0f64; N_STATE * N_SIGMA];
        for k in 0..N_SIGMA {
            for r in 0..N_STATE {
                w_prime[k * N_STATE + r] = sigma_pts[k * N_STATE + r] - pred_state[r];
            }
        }
        let mut pred_root = [0.0f64; N_STATE * N_STATE];
        if !sigma_point_root(&w_prime, N_STATE, N_SIGMA, &self.proc_noise_root, &mut pred_root) {
            return false;
        }
        sigma_pts[..N_STATE].copy_from_slice(&pred_state);
        w_prime[..N_STATE].fill(0.0);
        for c in 0..N_STATE {
            for r in 0..N_STATE {
                let delta = pred_root[c * N_STATE + r] * sigma_scale;
                sigma_pts[(1 + c) * N_STATE + r] = pred_state[r] + delta;
                sigma_pts[(1 + N_STATE + c) * N_STATE + r] = pred_state[r] - delta;
                w_prime[(1 + c) * N_STATE + r] = delta;
                w_prime[(1 + N_STATE + c) * N_STATE + r] = -delta;
            }
        }
        let mut meas_sig = [0.0f64; N_MEAS * N_SIGMA];
        for k in 0..N_SIGMA {
            let mut s = [0.0f64; N_STATE];
            s.copy_from_slice(&sigma_pts[k * N_STATE..(k + 1) * N_STATE]);
            let m = meas_model6(&s);
            meas_sig[k * N_MEAS..(k + 1) * N_MEAS].copy_from_slice(&m);
        }
        let mut z_pred = [0.0f64; N_MEAS];
        for r in 0..N_MEAS {
            let mut sum = SIGMA_WM0 * meas_sig[r];
            for k in 1..N_SIGMA {
                sum += SIGMA_WMI * meas_sig[k * N_MEAS + r];
            }
            z_pred[r] = sum;
        }
        let mut z_prime = [0.0f64; N_MEAS * N_SIGMA];
        for k in 0..N_SIGMA {
            for r in 0..N_MEAS {
                z_prime[k * N_MEAS + r] = meas_sig[k * N_MEAS + r] - z_pred[r];
            }
        }
        let mut innovation = [0.0f64; N_MEAS];
        for r in 0..N_MEAS {
            innovation[r] = z[r] - z_pred[r];
        }
        let mut inn_root = [0.0f64; N_MEAS * N_MEAS];
        if !sigma_point_root(&z_prime, N_MEAS, N_SIGMA, &self.meas_noise_root, &mut inn_root) {
            return false;
        }
        let mut cross = [0.0f64; N_STATE * N_MEAS];
        cross_correlation(&w_prime, &z_prime, N_STATE, N_MEAS, N_SIGMA, &mut cross);
        if !whiten(&mut cross, N_STATE, &mut innovation, N_MEAS, &inn_root) {
            return false;
        }
        let mut next_state = pred_state;
        for r in 0..N_STATE {
            let mut d = 0.0f64;
            for c in 0..N_MEAS {
                d += cross[c * N_STATE + r] * innovation[c];
            }
            next_state[r] += d;
        }
        let rc = rank_update_lower(&mut pred_root, N_STATE, &cross, N_MEAS, -1.0);
        if rc >= 0 || !next_state.iter().all(|x| x.is_finite()) {
            return false;
        }
        self.state = next_state;
        self.root_cov = pred_root;
        true
    }

    pub fn step(&mut self, dt: f64, z: &[f64; N_MEAS]) -> bool {
        #[cfg(feature = "rattle")]
        {
            let mode = crate::rattle_bridge::current_mode();
            if mode != crate::rattle_bridge::RattleMode::Rust {
                return crate::rattle_bridge::ukf12_step_rattle(
                    mode,
                    dt,
                    z,
                    &mut self.state,
                    &mut self.root_cov,
                    &self.proc_noise_root,
                    &self.meas_noise_root,
                );
            }
        }

        // 1. Exact 4x4 linear RK4 transition operator Phi(dt) shared across 3 decoupled axes.
        let col_v = rk4_axis4_col(dt, 0.0, 1.0, 0.0, 0.0);
        let col_a = rk4_axis4_col(dt, 0.0, 0.0, 1.0, 0.0);
        let col_b = rk4_axis4_col(dt, 0.0, 0.0, 0.0, 1.0);

        let mut pred_state = [0.0f64; N_STATE];
        for ax in 0..3 {
            let p = self.state[ax];
            let v = self.state[3 + ax];
            let a = self.state[6 + ax];
            let b = self.state[9 + ax];
            pred_state[ax] = p + col_v[0] * v + col_a[0] * a + col_b[0] * b;
            pred_state[3 + ax] = col_v[1] * v + col_a[1] * a + col_b[1] * b;
            pred_state[6 + ax] = col_v[2] * v + col_a[2] * a + col_b[2] * b;
            pred_state[9 + ax] = col_b[3] * b;
        }

        // 2. Propagate 12 columns of root_cov: F = Phi * root_cov, P_pred = F*F^T + Q_r*Q_r^T.
        let mut f_cols = [0.0f64; N_STATE * N_STATE];
        for c in 0..12 {
            let off = c * 12;
            for ax in 0..3 {
                let p = self.root_cov[off + ax];
                let v = self.root_cov[off + 3 + ax];
                let a = self.root_cov[off + 6 + ax];
                let b = self.root_cov[off + 9 + ax];
                f_cols[off + ax] = p + col_v[0] * v + col_a[0] * a + col_b[0] * b;
                f_cols[off + 3 + ax] = col_v[1] * v + col_a[1] * a + col_b[1] * b;
                f_cols[off + 6 + ax] = col_v[2] * v + col_a[2] * a + col_b[2] * b;
                f_cols[off + 9 + ax] = col_b[3] * b;
            }
        }
        let mut p_pred = [0.0f64; N_STATE * N_STATE];
        syrk12_add(&mut p_pred, &f_cols);
        syrk12_add(&mut p_pred, &self.proc_noise_root);

        let mut pred_root = [0.0f64; N_STATE * N_STATE];
        if !chol12_lower(&p_pred, &mut pred_root) {
            return self.step_qr_fallback(dt, z);
        }

        // 3. Measurement sigma points evaluated 4-wide (auto-vectorizable).
        let sigma_scale = SCALED_DIM.sqrt();
        let z0 = meas_model6(&pred_state);
        let mut zp_arr = [[0.0f64; N_MEAS]; N_STATE];
        let mut zm_arr = [[0.0f64; N_MEAS]; N_STATE];
        let mut sum_m = [0.0f64; N_MEAS];
        for c in 0..N_STATE {
            let off = c * 12;
            let d0 = pred_root[off] * sigma_scale;
            let d1 = pred_root[off + 1] * sigma_scale;
            let d2 = pred_root[off + 2] * sigma_scale;
            let d3 = pred_root[off + 3] * sigma_scale;
            let d4 = pred_root[off + 4] * sigma_scale;
            let d5 = pred_root[off + 5] * sigma_scale;
            let d9 = pred_root[off + 9] * sigma_scale;
            let d10 = pred_root[off + 10] * sigma_scale;
            let d11 = pred_root[off + 11] * sigma_scale;

            let sp0 = pred_state[0] + d0;
            let sp1 = pred_state[1] + d1;
            let sp2 = pred_state[2] + d2;
            let rp = (sp0 * sp0 + sp1 * sp1 + sp2 * sp2 + 1.0).sqrt();
            let mp = [
                rp + (pred_state[9] + d9),
                sp1 / rp + 0.1 * (pred_state[10] + d10),
                sp2 + (pred_state[11] + d11),
                (pred_state[3] + d3) + 0.25 * (pred_state[9] + d9),
                (pred_state[4] + d4) + 0.25 * (pred_state[10] + d10),
                (pred_state[5] + d5) + 0.25 * (pred_state[11] + d11),
            ];

            let sm0 = pred_state[0] - d0;
            let sm1 = pred_state[1] - d1;
            let sm2 = pred_state[2] - d2;
            let rm = (sm0 * sm0 + sm1 * sm1 + sm2 * sm2 + 1.0).sqrt();
            let mm = [
                rm + (pred_state[9] - d9),
                sm1 / rm + 0.1 * (pred_state[10] - d10),
                sm2 + (pred_state[11] - d11),
                (pred_state[3] - d3) + 0.25 * (pred_state[9] - d9),
                (pred_state[4] - d4) + 0.25 * (pred_state[10] - d10),
                (pred_state[5] - d5) + 0.25 * (pred_state[11] - d11),
            ];

            zp_arr[c] = mp;
            zm_arr[c] = mm;
            for i in 0..N_MEAS {
                sum_m[i] += mp[i] + mm[i];
            }
        }

        let mut z_pred = [0.0f64; N_MEAS];
        let mut innovation = [0.0f64; N_MEAS];
        for i in 0..N_MEAS {
            z_pred[i] = SIGMA_WM0 * z0[i] + SIGMA_WMI * sum_m[i];
            innovation[i] = z[i] - z_pred[i];
        }

        // 4. Innovation covariance SYRK + chol6.
        let mut s_cov = [0.0f64; N_MEAS * N_MEAS];
        let mut dz0 = [0.0f64; N_MEAS];
        for i in 0..N_MEAS {
            dz0[i] = z0[i] - z_pred[i];
        }
        for j in 0..N_MEAS {
            let vj = SIGMA_WC0 * dz0[j];
            for r in j..N_MEAS {
                s_cov[j * 6 + r] = vj * dz0[r];
            }
        }
        for c in 0..N_STATE {
            let mut dzp = [0.0f64; N_MEAS];
            let mut dzm = [0.0f64; N_MEAS];
            for i in 0..N_MEAS {
                dzp[i] = zp_arr[c][i] - z_pred[i];
                dzm[i] = zm_arr[c][i] - z_pred[i];
            }
            for j in 0..N_MEAS {
                let pj = SIGMA_WCI * dzp[j];
                let mj = SIGMA_WCI * dzm[j];
                for r in j..N_MEAS {
                    s_cov[j * 6 + r] += pj * dzp[r] + mj * dzm[r];
                }
            }
        }
        for c in 0..N_MEAS {
            let src = &self.meas_noise_root[c * 6..(c + 1) * 6];
            for j in 0..N_MEAS {
                let qj = src[j];
                if qj != 0.0 {
                    for r in j..N_MEAS {
                        s_cov[j * 6 + r] += qj * src[r];
                    }
                }
            }
        }
        let mut inn_root = [0.0f64; N_MEAS * N_MEAS];
        if !chol6_lower(&s_cov, &mut inn_root) {
            return self.step_qr_fallback(dt, z);
        }

        // 5. Antisymmetric cross-correlation exploiting lower-triangular pred_root.
        let wci_scale = SIGMA_WCI * sigma_scale;
        let mut cross = [0.0f64; N_STATE * N_MEAS];
        for c in 0..N_STATE {
            let pr_col = &pred_root[c * 12..(c + 1) * 12];
            for mc in 0..N_MEAS {
                let factor = wci_scale * (zp_arr[c][mc] - zm_arr[c][mc]);
                let cr_col = &mut cross[mc * 12..(mc + 1) * 12];
                for r in c..N_STATE {
                    cr_col[r] += pr_col[r] * factor;
                }
            }
        }

        // 6. Whitening, state update, and SYRK + Cholesky posterior root.
        if !whiten(&mut cross, N_STATE, &mut innovation, N_MEAS, &inn_root) {
            return false;
        }
        let mut next_state = pred_state;
        for c in 0..N_MEAS {
            let inv = innovation[c];
            let cr_col = &cross[c * 12..(c + 1) * 12];
            for r in 0..N_STATE {
                next_state[r] += cr_col[r] * inv;
            }
        }

        syrk12_sub6(&mut p_pred, &cross);
        let mut post_root = [0.0f64; N_STATE * N_STATE];
        if !chol12_lower(&p_pred, &mut post_root) {
            let rc = rank_update_lower(&mut pred_root, N_STATE, &cross, N_MEAS, -1.0);
            if rc >= 0 {
                return false;
            }
            post_root = pred_root;
        }
        if !next_state.iter().all(|x| x.is_finite()) {
            return false;
        }
        self.state = next_state;
        self.root_cov = post_root;
        true
    }
}
