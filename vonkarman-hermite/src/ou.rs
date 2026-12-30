//! The Ornstein-Uhlenbeck diagonal, and the ETD coefficients built on it.
//!
//! This is the module that earns the crate. On the torus, `exp(dt Lap)` is diagonal in Fourier and
//! ETD-RK4 treats the linear part exactly. In similarity variables the linear part is
//!
//! ```text
//!     L_G = Lap - (1/2) y . grad - 1
//! ```
//!
//! which is diagonal in the Hermite basis with eigenvalues
//!
//! ```text
//!     L_G phi_{n1} phi_{n2} phi_{n3}  =  ( -(n1 + n2 + n3)/2 - 1 ) phi_{n1} phi_{n2} phi_{n3},
//! ```
//!
//! so the same exponential integrator applies unchanged. The top of the spectrum is `-1` at
//! `n = 0` and the gap to the next level is exactly `1/2`.
//!
//! # Why the gap is the number to watch
//!
//! The linearisation of the rescaled flow at a profile is `L_G` plus the strain, the radial
//! velocity and a nonlocal term. `L_G` alone puts everything at `-1` or below, so the entire
//! budget for an eigenvalue to reach the imaginary axis is that `1` of headroom, and it has to be
//! paid for by the strain. That is the same inequality a Type-I rigidity argument controls,
//! approached from the spectral side.
//!
//! Two eigenvalues are known in advance and are not bifurcations: translation of the blow-up point
//! sits at exactly `+1/2` and rotation of the frame at exactly `0`, for every profile. Any crossing
//! test has to quotient those six directions out before a crossing means anything.

use vonkarman_core::Float;

/// Eigenvalue of `d^2/dy^2 - (y/2) d/dy` on the `n`-th Hermite function: `-n/2`.
///
/// The one-dimensional piece, without the `-1` that the three-dimensional operator carries.
pub fn ou_eigenvalue_1d<F: Float>(n: usize) -> F {
    -F::from_f64(n as f64) / F::TWO
}

/// Eigenvalue of `L_G = Lap - (1/2) y . grad - 1` on `phi_{n1} phi_{n2} phi_{n3}`.
///
/// Equal to `-(n1 + n2 + n3)/2 - 1`. Strictly negative for every multi-index, which is why the
/// linear part alone can never place an eigenvalue on the imaginary axis.
pub fn ou_eigenvalue_3d<F: Float>(n1: usize, n2: usize, n3: usize) -> F {
    -F::from_f64((n1 + n2 + n3) as f64) / F::TWO - F::ONE
}

/// The diagonal of `L_G` over a tensor-product Hermite truncation, with the ETD coefficients that
/// an exponential integrator needs.
#[derive(Clone, Debug)]
pub struct OuDiagonal<F: Float> {
    /// Modes retained per direction.
    pub modes: usize,
    /// `lambda[i]` for the flattened multi-index `i = (n1 * modes + n2) * modes + n3`.
    pub lambda: Vec<F>,
}

impl<F: Float> OuDiagonal<F> {
    /// Build the diagonal for a `modes^3` tensor truncation.
    pub fn new(modes: usize) -> Self {
        let mut lambda = Vec::with_capacity(modes * modes * modes);
        for n1 in 0..modes {
            for n2 in 0..modes {
                for n3 in 0..modes {
                    lambda.push(ou_eigenvalue_3d::<F>(n1, n2, n3));
                }
            }
        }
        Self { modes, lambda }
    }

    /// The top of the spectrum, `-1`, attained at the constant mode.
    pub fn spectral_top(&self) -> F {
        -F::ONE
    }

    /// The gap between the top of the spectrum and the next level, `1/2`.
    pub fn spectral_gap(&self) -> F {
        F::ONE / F::TWO
    }

    /// `exp(h lambda)` on the diagonal, the exact propagator of the linear part over a step `h`.
    pub fn exp_step(&self, h: F) -> Vec<F> {
        self.lambda.iter().map(|l| (h * *l).exp()).collect()
    }

    /// The first ETD function `phi_1(z) = (e^z - 1) / z` at `z = h lambda`, per mode.
    ///
    /// Evaluated by its series when `|z|` is small, because the closed form loses every digit to
    /// cancellation as `z -> 0`. Here `lambda <= -1` so `z` is never near zero for a sane step, and
    /// the series branch is a guard for the small-step limit rather than the working path.
    pub fn phi1_step(&self, h: F) -> Vec<F> {
        self.lambda
            .iter()
            .map(|l| {
                let z = h * *l;
                if z.abs().to_f64() < 1e-3 {
                    // 1 + z/2 + z^2/6 + z^3/24
                    F::ONE + z / F::TWO + z * z / F::from_f64(6.0) + z * z * z / F::from_f64(24.0)
                } else {
                    (z.exp() - F::ONE) / z
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::HermiteBasis;
    use crate::quadrature::{orthonormal_derivative, orthonormal_values};

    /// THE CLAIM THE CRATE RESTS ON: `L_G` is diagonal in this basis.
    ///
    /// Applied pointwise at every quadrature node, using only the two recurrence facts
    /// `phi_n' = sqrt(n/2) phi_{n-1}` and `phi_n'' = sqrt(n(n-1))/2 phi_{n-2}`, and compared
    /// against `-(n/2) phi_n`. This is the differential oracle in the sense the rest of the
    /// workspace uses the term: an independent evaluation of the same quantity, not a rerun of the
    /// same code path.
    #[test]
    fn ou_operator_is_diagonal_in_the_hermite_basis() {
        let m = 20;
        let quad = crate::quadrature::GaussHermite::<f64>::new(m);
        for &y in &quad.nodes {
            let phi = orthonormal_values::<f64>(y, m);
            for n in 0..m - 1 {
                let d1 = orthonormal_derivative::<f64>(&phi, n);
                // phi_n'' = sqrt(n/2) phi_{n-1}' = sqrt(n(n-1))/2 phi_{n-2}
                let d2 = if n < 2 {
                    0.0
                } else {
                    ((n * (n - 1)) as f64).sqrt() / 2.0 * phi[n - 2]
                };
                let applied = d2 - y / 2.0 * d1;
                let want = ou_eigenvalue_1d::<f64>(n) * phi[n];
                assert!(
                    (applied - want).abs() < 1e-9 * phi[n].abs().max(1.0),
                    "n={n} y={y}: got {applied:e} want {want:e}"
                );
            }
        }
    }

    /// The same statement through the transform rather than pointwise: apply `L_G` to a modal
    /// field and confirm the result is the field with each coefficient scaled by its eigenvalue.
    #[test]
    fn ou_diagonal_through_the_transform() {
        let m = 16;
        let b = HermiteBasis::<f64>::new(m, m);
        let c: Vec<f64> = (0..m).map(|n| 1.0 / (2.0 + n as f64)).collect();
        // build L_G c pointwise, then transform back
        let mut applied = vec![0.0; b.quad.len()];
        for (ai, &y) in applied.iter_mut().zip(b.quad.nodes.iter()) {
            let phi = orthonormal_values::<f64>(y, m);
            let mut s = 0.0;
            for n in 0..m {
                let d1 = orthonormal_derivative::<f64>(&phi, n);
                let d2 = if n < 2 {
                    0.0
                } else {
                    ((n * (n - 1)) as f64).sqrt() / 2.0 * phi[n - 2]
                };
                s += c[n] * (d2 - y / 2.0 * d1);
            }
            *ai = s;
        }
        let got = b.analyse(&applied);
        for n in 0..m - 2 {
            let want = ou_eigenvalue_1d::<f64>(n) * c[n];
            assert!(
                (got[n] - want).abs() < 1e-9,
                "mode {n}: {} vs {want}",
                got[n]
            );
        }
    }

    /// The spectrum is strictly negative, tops out at `-1`, and has gap `1/2`. These three
    /// numbers are what a crossing argument is measured against.
    #[test]
    fn spectrum_top_and_gap() {
        let d = OuDiagonal::<f64>::new(6);
        assert!(
            d.lambda.iter().all(|l| *l < 0.0),
            "L_G has a non-negative eigenvalue"
        );
        let top = d.lambda.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        assert!(
            (top - (-1.0)).abs() < 1e-15,
            "top of spectrum {top}, want -1"
        );
        let mut sorted: Vec<f64> = d.lambda.clone();
        sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
        let next = *sorted.iter().find(|l| **l < top - 1e-12).unwrap();
        assert!(
            (top - next - 0.5).abs() < 1e-15,
            "gap {} want 0.5",
            top - next
        );
        assert!((d.spectral_gap() - 0.5).abs() < 1e-15);
        assert!((d.spectral_top() - (-1.0)).abs() < 1e-15);
    }

    /// The ETD pieces agree with their definitions, including in the small-`z` limit where the
    /// closed form is the one that fails.
    #[test]
    fn etd_coefficients_match_their_definitions() {
        let d = OuDiagonal::<f64>::new(4);
        let h = 0.05;
        let e = d.exp_step(h);
        let p1 = d.phi1_step(h);
        for (i, l) in d.lambda.iter().enumerate() {
            let z = h * l;
            assert!((e[i] - z.exp()).abs() < 1e-14, "exp mode {i}");
            assert!((p1[i] - (z.exp() - 1.0) / z).abs() < 1e-12, "phi1 mode {i}");
        }
        // the series branch, where the closed form would cancel away its digits
        let tiny = OuDiagonal::<f64> {
            modes: 1,
            lambda: vec![-1e-6],
        };
        let p = tiny.phi1_step(1.0);
        assert!((p[0] - 1.0).abs() < 1e-6, "phi1 near zero was {}", p[0]);
        assert!(
            (p[0] - (1.0 - 0.5e-6)).abs() < 1e-12,
            "phi1 series wrong at z = -1e-6"
        );
    }
}
