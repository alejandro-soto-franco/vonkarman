//! The orthonormal Hermite basis and the transform between nodal and modal values.
//!
//! This is the analogue of the FFT in the torus solver, and the place where the analogy costs
//! something: there is no `O(m log m)` Hermite transform with a cuFFT behind it, so the transform
//! here is the dense `O(m^2)` matrix product. For a one-dimensional line of `m` modes that is
//! cheap; for a three-dimensional tensor grid it is applied direction by direction, giving
//! `O(m^4)` for an `m^3` grid rather than the `O(m^3 log m)` a Fourier solver would pay.
//!
//! That cost is the reason a profile search reduces to axisymmetric-with-swirl when `m` grows:
//! two dimensions plus the periodic time, rather than three plus time.

use crate::quadrature::{GaussHermite, orthonormal_derivative, orthonormal_values};
use vonkarman_core::Float;

/// The orthonormal Hermite basis for the weight `exp(-y^2/4)`, sampled on a Gauss-Hermite grid.
///
/// Holds the `m x m` matrix `V[i][n] = phi_n(y_i)` together with the quadrature, which is
/// everything needed for both directions of the transform:
///
/// ```text
///     analyse:     c_n   = sum_i w_i phi_n(y_i) f(y_i)
///     synthesise:  f(y_i) = sum_n c_n phi_n(y_i)
/// ```
///
/// The first is exact whenever `f` is a polynomial of degree at most `m - 1`, because the rule
/// integrates degree `2m - 1` and the integrand `phi_n f` has degree at most `2m - 2`.
#[derive(Clone, Debug)]
pub struct HermiteBasis<F: Float> {
    /// The quadrature the basis is sampled on.
    pub quad: GaussHermite<F>,
    /// `values[i][n] = phi_n(y_i)`, for `n` in `0 .. modes`.
    pub values: Vec<Vec<F>>,
    /// `derivs[i][n] = phi_n'(y_i) = sqrt(n/2) phi_{n-1}(y_i)`.
    pub derivs: Vec<Vec<F>>,
    /// Number of retained modes, at most the number of quadrature points.
    pub modes: usize,
}

impl<F: Float> HermiteBasis<F> {
    /// Build a basis of `modes` functions sampled on a `points`-point rule.
    ///
    /// `points >= modes` is required, and `points = modes` is the usual choice. Taking more points
    /// than modes over-integrates, which costs time and buys exactness for products of higher
    /// degree; that is what a quadratic nonlinearity wants, so a profile solver typically builds
    /// the rule at `3 modes / 2` in the same spirit as the `3/2` dealiasing on the torus.
    pub fn new(modes: usize, points: usize) -> Self {
        assert!(modes > 0, "need at least one mode");
        assert!(
            points >= modes,
            "quadrature must have at least as many points as modes"
        );
        let quad = GaussHermite::<F>::new(points);
        let mut values = Vec::with_capacity(points);
        let mut derivs = Vec::with_capacity(points);
        for i in 0..points {
            let phi = orthonormal_values::<F>(quad.nodes[i], modes.saturating_sub(1));
            let mut d = Vec::with_capacity(modes);
            for n in 0..modes {
                d.push(orthonormal_derivative::<F>(&phi, n));
            }
            values.push(phi);
            derivs.push(d);
        }
        Self {
            quad,
            values,
            derivs,
            modes,
        }
    }

    /// Nodal to modal: `c_n = sum_i w_i phi_n(y_i) f_i`.
    pub fn analyse(&self, f: &[F]) -> Vec<F> {
        assert_eq!(
            f.len(),
            self.quad.len(),
            "nodal vector must match the quadrature"
        );
        let mut c = vec![F::ZERO; self.modes];
        for (i, fi) in f.iter().enumerate() {
            let w = self.quad.weights[i];
            for (cn, vn) in c.iter_mut().zip(self.values[i].iter()) {
                *cn += w * *vn * *fi;
            }
        }
        c
    }

    /// Modal to nodal: `f_i = sum_n c_n phi_n(y_i)`.
    pub fn synthesise(&self, c: &[F]) -> Vec<F> {
        assert_eq!(
            c.len(),
            self.modes,
            "modal vector must match the mode count"
        );
        let mut f = vec![F::ZERO; self.quad.len()];
        for (i, fi) in f.iter_mut().enumerate() {
            let mut s = F::ZERO;
            for (cn, vn) in c.iter().zip(self.values[i].iter()) {
                s += *cn * *vn;
            }
            *fi = s;
        }
        f
    }

    /// Evaluate `d/dy` of a modal field at the nodes, using `phi_n' = sqrt(n/2) phi_{n-1}`.
    ///
    /// Exact on the retained subspace, since the derivative of a degree `m - 1` polynomial has
    /// degree `m - 2` and stays inside it. This is the property that makes the basis usable for a
    /// differential operator at all, and it is the Hermite counterpart of multiplying by `i k`.
    pub fn derivative_at_nodes(&self, c: &[F]) -> Vec<F> {
        assert_eq!(
            c.len(),
            self.modes,
            "modal vector must match the mode count"
        );
        let mut f = vec![F::ZERO; self.quad.len()];
        for (i, fi) in f.iter_mut().enumerate() {
            let mut s = F::ZERO;
            for (cn, dn) in c.iter().zip(self.derivs[i].iter()) {
                s += *cn * *dn;
            }
            *fi = s;
        }
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Orthonormality, measured through the quadrature that the transform actually uses. If this
    /// holds then `analyse` and `synthesise` are inverse on the retained subspace, which is the
    /// next test; it is checked separately so a failure says which of the two is at fault.
    #[test]
    fn basis_is_orthonormal_under_the_rule() {
        let m = 24;
        let b = HermiteBasis::<f64>::new(m, m);
        for p in 0..m {
            for q in 0..m {
                let mut s = 0.0;
                for i in 0..b.quad.len() {
                    s += b.quad.weights[i] * b.values[i][p] * b.values[i][q];
                }
                let want = if p == q { 1.0 } else { 0.0 };
                assert!(
                    (s - want).abs() < 1e-11,
                    "<phi_{p}, phi_{q}> = {s:e}, want {want}"
                );
            }
        }
    }

    /// The transform round-trips on the retained subspace.
    #[test]
    fn analyse_synthesise_round_trip() {
        let m = 20;
        let b = HermiteBasis::<f64>::new(m, m);
        let c: Vec<f64> = (0..m).map(|n| 1.0 / (1.0 + n as f64).powi(2)).collect();
        let f = b.synthesise(&c);
        let back = b.analyse(&f);
        for n in 0..m {
            assert!(
                (back[n] - c[n]).abs() < 1e-11,
                "mode {n}: {} vs {}",
                back[n],
                c[n]
            );
        }
    }

    /// The derivative is exact on the subspace, checked against a field whose derivative is known
    /// in closed form rather than against a finite difference, which would only measure the step.
    #[test]
    fn derivative_is_exact_on_the_subspace() {
        let m = 16;
        let b = HermiteBasis::<f64>::new(m, m);
        // phi_5, whose derivative is sqrt(5/2) phi_4 exactly
        let mut c = vec![0.0; m];
        c[5] = 1.0;
        let got = b.derivative_at_nodes(&c);
        let mut c4 = vec![0.0; m];
        c4[4] = (5.0_f64 / 2.0).sqrt();
        let want = b.synthesise(&c4);
        for i in 0..b.quad.len() {
            assert!(
                (got[i] - want[i]).abs() < 1e-10,
                "node {i}: {} vs {}",
                got[i],
                want[i]
            );
        }
    }

    /// A polynomial is represented exactly: `y^3` has an exact expansion in `phi_0 .. phi_3`, so a
    /// basis of four modes reproduces it at every node to rounding.
    #[test]
    fn polynomial_is_represented_exactly() {
        let b = HermiteBasis::<f64>::new(4, 8);
        let f: Vec<f64> = b.quad.nodes.iter().map(|y| y.powi(3)).collect();
        let c = b.analyse(&f);
        let back = b.synthesise(&c);
        for i in 0..b.quad.len() {
            assert!(
                (back[i] - f[i]).abs() < 1e-10 * f[i].abs().max(1.0),
                "node {i}: {} vs {}",
                back[i],
                f[i]
            );
        }
    }
}
