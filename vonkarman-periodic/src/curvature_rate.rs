//! Affine split of `d/dt G` into its Euler and viscous parts, for the integral
//! functionals of [`vonkarman_diag::curvature`].
//!
//! # What the split is
//!
//! The vorticity equation is
//!
//! ```text
//! d om / dt = curl(u x om) + nu Lap om,
//! ```
//!
//! and every tracked functional `G` is a smooth functional of `om` alone. So
//!
//! ```text
//! d/dt G = <dG/dom, curl(u x om)> + nu <dG/dom, Lap om> = E[G] + nu V[G],
//! ```
//!
//! affine in `nu`, with both parts evaluated at the SAME instantaneous state.
//! That is the point: `E` and `V` are read off one trajectory at one time, and a
//! second positive viscosity is then a CHECK on the split rather than the way it
//! is obtained. No zero-viscosity field is ever evaluated.
//!
//! # How it is measured
//!
//! Not by deriving `dG/dom`, which for `tau` and `chi` would need the variation
//! of a third derivative. By central differences in the STATE:
//!
//! ```text
//! E[G] = (G[om + h p] - G[om - h p]) / (2h),   p = curl(u x om),
//! V[G] = (G[om + h q] - G[om - h q]) / (2h),   q = Lap om,
//! ```
//!
//! with `h` fixed relative to the state so the step is scale-free. Both `p` and
//! `q` are curls, hence divergence-free, so every perturbed state is a legitimate
//! vorticity field and no projection is needed. The two directions are built in
//! spectral space from their symbols, so nothing is differenced in space or in
//! time.
//!
//! Truncation is `O(eps^2)` relative and round-off is `O(1e-16/eps)`, which at the
//! default `eps = 1e-5` puts both near `1e-10`. `curvature_rates` returns the
//! step it used so the balance is auditable, and halving it is the convergence
//! test in `tests/curvature_validation.rs`.

use crate::nonlinear::compute_nonlinear;
use ndarray::Array3;
use num_complex::Complex;
use vonkarman_core::field::GridSpec;
use vonkarman_core::spectral_ops::SpectralOps;
use vonkarman_diag::curvature::{Functionals, functionals};
use vonkarman_fft::FftBackend;

/// Euler and viscous parts of `d/dt G` for the whole family of functionals.
#[derive(Debug, Clone, Copy)]
pub struct CurvatureRates {
    /// `E[G]`, the Euler part. Independent of `nu`.
    pub euler: Functionals,
    /// `V[G]`, the coefficient of `nu`. Its SIGN for `K` is the open question:
    /// Constantin's favourable sign is a statement about the Euler curvature
    /// equation, and whether viscosity preserves it is what this measures.
    pub viscous: Functionals,
    /// Relative step used for the Euler direction.
    pub h_euler: f64,
    /// Relative step used for the viscous direction.
    pub h_viscous: f64,
}

impl CurvatureRates {
    /// `d/dt G = E[G] + nu V[G]`, the affine reconstruction at one viscosity.
    pub fn total(&self, nu: f64) -> Functionals {
        let e = self.euler.as_array();
        let v = self.viscous.as_array();
        let t: Vec<f64> = e.iter().zip(v.iter()).map(|(a, b)| a + nu * b).collect();
        Functionals {
            k: t[0],
            a: t[1],
            bf: t[2],
            th: t[3],
            tw: t[4],
            mu1: t[5],
            mu2: t[6],
            ta: t[7],
            ch: t[8],
            l32: t[9],
            r: t[10],
        }
    }
}

/// Spectral 2-norm of a spectral vector field, with the r2c Hermitian weighting.
/// Used only to fix the perturbation step relative to the state, so the transform
/// normalisation cancels in the ratio and is never assumed.
fn spectral_norm(a_hat: &[Array3<Complex<f64>>; 3], grid: &GridSpec) -> f64 {
    let (snx, sny, snz) = grid.spectral_shape();
    let nyq = grid.nz / 2;
    let even_nz = grid.nz.is_multiple_of(2);
    let mut s = 0.0;
    for ix in 0..snx {
        for iy in 0..sny {
            for iz in 0..snz {
                let weight = if iz == 0 || (even_nz && iz == nyq) {
                    1.0
                } else {
                    2.0
                };
                for c in 0..3 {
                    let w = a_hat[c][[ix, iy, iz]];
                    s += weight * (w.re * w.re + w.im * w.im);
                }
            }
        }
    }
    s.sqrt()
}

/// `a_hat + s * b_hat`, componentwise.
fn axpy(
    a_hat: &[Array3<Complex<f64>>; 3],
    b_hat: &[Array3<Complex<f64>>; 3],
    s: f64,
) -> [Array3<Complex<f64>>; 3] {
    std::array::from_fn(|c| {
        let mut out = a_hat[c].clone();
        out.zip_mut_with(&b_hat[c], |x, y| {
            x.re += s * y.re;
            x.im += s * y.im;
        });
        out
    })
}

/// Euler and viscous rates of every tracked functional at one state.
///
/// `eps` is the relative perturbation amplitude; `1e-5` is the balanced choice
/// between `O(eps^2)` truncation and `O(1e-16/eps)` round-off. Costs four
/// evaluations of [`functionals`] (30 inverse transforms each) plus one dealiased
/// nonlinear term, so it is far heavier than the diagnostic itself and belongs at
/// a coarser cadence.
///
/// `u_hat` must be divergence-free.
pub fn curvature_rates(
    u_hat: &[Array3<Complex<f64>>; 3],
    ops: &SpectralOps<f64>,
    backend: &dyn FftBackend<f64>,
    padded_backend: &dyn FftBackend<f64>,
    grid: &GridSpec,
    eps: f64,
) -> CurvatureRates {
    let (snx, sny, snz) = grid.spectral_shape();
    let shape = (snx, sny, snz);
    let zero = Complex { re: 0.0, im: 0.0 };

    let mut omega_hat: [Array3<Complex<f64>>; 3] =
        std::array::from_fn(|_| Array3::from_elem(shape, zero));
    ops.curl(u_hat, &mut omega_hat);

    // Euler direction p = curl(u x om). compute_nonlinear returns the Leray-projected
    // rotation-form term P(u x om); the curl of the removed gradient vanishes, so
    // curl P(u x om) = curl(u x om) = (om . Grad) u - (u . Grad) om exactly.
    let mut n_hat: [Array3<Complex<f64>>; 3] =
        std::array::from_fn(|_| Array3::from_elem(shape, zero));
    compute_nonlinear(ops, backend, padded_backend, grid, u_hat, &mut n_hat);
    let mut p_hat: [Array3<Complex<f64>>; 3] =
        std::array::from_fn(|_| Array3::from_elem(shape, zero));
    ops.curl(&n_hat, &mut p_hat);

    // Viscous direction q = Lap om, symbol -|k|^2.
    let mut q_hat: [Array3<Complex<f64>>; 3] =
        std::array::from_fn(|_| Array3::from_elem(shape, zero));
    for c in 0..3 {
        for ix in 0..snx {
            for iy in 0..sny {
                for iz in 0..snz {
                    let k2 = ops.k_mag_sq[[ix, iy, iz]];
                    let w = omega_hat[c][[ix, iy, iz]];
                    q_hat[c][[ix, iy, iz]] = Complex {
                        re: -k2 * w.re,
                        im: -k2 * w.im,
                    };
                }
            }
        }
    }

    let nw = spectral_norm(&omega_hat, grid);
    let np = spectral_norm(&p_hat, grid);
    let nq = spectral_norm(&q_hat, grid);
    let h_e = if np > 0.0 { eps * nw / np } else { 0.0 };
    let h_v = if nq > 0.0 { eps * nw / nq } else { 0.0 };

    let euler = if h_e > 0.0 {
        let plus = functionals(&axpy(&omega_hat, &p_hat, h_e), ops, grid);
        let minus = functionals(&axpy(&omega_hat, &p_hat, -h_e), ops, grid);
        plus.central_difference(&minus, h_e)
    } else {
        Functionals::default()
    };
    let viscous = if h_v > 0.0 {
        let plus = functionals(&axpy(&omega_hat, &q_hat, h_v), ops, grid);
        let minus = functionals(&axpy(&omega_hat, &q_hat, -h_v), ops, grid);
        plus.central_difference(&minus, h_v)
    } else {
        Functionals::default()
    };

    CurvatureRates {
        euler,
        viscous,
        h_euler: h_e,
        h_viscous: h_v,
    }
}
