//! Gauss-Hermite quadrature for the weight `exp(-y^2/4)` on the whole line.
//!
//! The weight is fixed by the similarity variables and is not the textbook `exp(-x^2)`: under
//! `y = 2x` the two differ by the factor `2` in `dy` and by the scaling of the nodes. Everything
//! here is stated in `y`, so no caller ever has to remember which convention a routine is in.
//!
//! # Method
//!
//! Nodes are the roots of the degree-`m` orthonormal Hermite polynomial for this weight, found by
//! Newton iteration on the three-term recurrence. Weights are the Christoffel numbers
//!
//! ```text
//!     lambda_i = 1 / sum_{n < m} phi_n(y_i)^2 .
//! ```
//!
//! Newton on the recurrence rather than Golub-Welsch on the Jacobi matrix, for two reasons. The
//! recurrence is stable in any precision, so the same code serves a future double-double `Float`
//! with no eigensolver to re-derive; and the Christoffel formula gives the weights from the same
//! recurrence, so there are no eigenvectors to accumulate. The unnormalised recurrence would
//! overflow near `m = 60`, which is why the orthonormal form is the one iterated.
//!
//! The rule integrates polynomials of degree `2m - 1` exactly against the weight, which is what
//! makes the matrix elements of a polynomial profile exact rather than approximate.

use vonkarman_core::Float;

/// Gauss-Hermite rule for `int_R f(y) exp(-y^2 / 4) dy = sum_i w_i f(y_i)`.
#[derive(Clone, Debug)]
pub struct GaussHermite<F: Float> {
    /// Nodes, ascending. Symmetric about zero.
    pub nodes: Vec<F>,
    /// Weights, positive, summing to `2 sqrt(pi)`.
    pub weights: Vec<F>,
}

/// Orthonormal Hermite polynomials for the weight `exp(-y^2/4)`, evaluated at `y`.
///
/// The recurrence is
///
/// ```text
///     phi_0     = (4 pi)^{-1/4}
///     phi_1     = y phi_0 / sqrt 2
///     phi_{n+1} = y phi_n / sqrt(2 (n+1))  -  sqrt(n / (n+1)) phi_{n-1}
/// ```
///
/// so that `int phi_m phi_n exp(-y^2/4) dy = delta_{mn}`. Returns `phi_0 .. phi_m` inclusive.
pub fn orthonormal_values<F: Float>(y: F, m: usize) -> Vec<F> {
    let mut phi = Vec::with_capacity(m + 1);
    let phi0 = F::from_f64((4.0 * std::f64::consts::PI).powf(-0.25));
    phi.push(phi0);
    if m == 0 {
        return phi;
    }
    phi.push(y * phi0 / F::TWO.sqrt());
    for n in 1..m {
        let nf = F::from_f64(n as f64);
        let np1 = F::from_f64((n + 1) as f64);
        let next = y * phi[n] / (F::TWO * np1).sqrt() - (nf / np1).sqrt() * phi[n - 1];
        phi.push(next);
    }
    phi
}

/// Derivative of the orthonormal basis: `phi_n' = sqrt(n/2) phi_{n-1}`.
///
/// This is the scaled form of `He_n' = n He_{n-1}`, and it is what makes the Ornstein-Uhlenbeck
/// operator diagonal: combining it with the recurrence gives
/// `phi_n'' - (y/2) phi_n' = -(n/2) phi_n` identically.
pub fn orthonormal_derivative<F: Float>(phi: &[F], n: usize) -> F {
    if n == 0 {
        F::ZERO
    } else {
        (F::from_f64(n as f64) / F::TWO).sqrt() * phi[n - 1]
    }
}

impl<F: Float> GaussHermite<F> {
    /// Build the `m`-point rule. Panics if `m == 0`.
    ///
    /// Cost is `O(m^2)`: each of `m/2` roots takes a bounded number of Newton steps and each step
    /// costs one `O(m)` recurrence sweep. The other half of the roots comes from the symmetry
    /// `y -> -y`, which is exact rather than computed.
    pub fn new(m: usize) -> Self {
        assert!(m > 0, "Gauss-Hermite rule needs at least one point");
        let mut nodes = vec![F::ZERO; m];
        let mut weights = vec![F::ZERO; m];

        // Roots are symmetric, so only the upper half is iterated. For odd m the centre root is
        // exactly zero and is set rather than solved, which keeps Newton away from a stationary
        // start when phi_m is odd.
        let half = m / 2;
        let mut previous = [0.0_f64; 2];
        for i in 0..half {
            // Newton runs in F, not in f64: the recurrence is stable in any precision, so a future
            // double-double Float refines to its own epsilon with no second algorithm. Only the
            // starting guess is f64, and a starting guess carries no error into the answer.
            let mut y = F::from_f64(Self::initial_guess(i, m, &previous));
            for _ in 0..100 {
                let phi = orthonormal_values::<F>(y, m);
                let p = phi[m];
                let dp = orthonormal_derivative::<F>(&phi, m);
                if dp.abs().to_f64() == 0.0 {
                    break;
                }
                let step = p / dp;
                y -= step;
                if step.abs() <= F::EPSILON_VAL * y.abs().max(F::ONE) {
                    break;
                }
            }
            previous[1] = previous[0];
            previous[0] = y.to_f64();
            // roots arrive largest first, so they fill inwards from both ends
            let hi = m - 1 - i;
            nodes[hi] = y;
            nodes[i] = -y;
        }
        if m % 2 == 1 {
            nodes[half] = F::ZERO;
        }

        for i in 0..m {
            let phi = orthonormal_values::<F>(nodes[i], m - 1);
            let mut s = F::ZERO;
            for v in phi.iter().take(m) {
                s += *v * *v;
            }
            weights[i] = s.recip();
        }
        Self { nodes, weights }
    }

    /// Newton starting points, in the `y` variable of the weight `exp(-y^2/4)`.
    ///
    /// These are the classical asymptotic estimates for the roots of the physicists' Hermite
    /// polynomial, scaled by the factor `2` that carries `exp(-x^2)` to `exp(-y^2/4)`. They put
    /// every start inside the basin of its own root, which is what stops Newton walking between
    /// neighbouring roots on a polynomial with `m` of them.
    fn initial_guess(i: usize, m: usize, previous: &[f64; 2]) -> f64 {
        let n = m as f64;
        let x = match i {
            0 => (2.0 * n + 1.0).sqrt() - 1.855_75 * (2.0 * n + 1.0).powf(-1.0 / 6.0),
            1 => previous[0] / 2.0 - 1.14 * n.powf(0.426) / (previous[0] / 2.0),
            2 => 1.86 * (previous[0] / 2.0) - 0.86 * (previous[1] / 2.0),
            3 => 1.91 * (previous[0] / 2.0) - 0.91 * (previous[1] / 2.0),
            _ => 2.0 * (previous[0] / 2.0) - (previous[1] / 2.0),
        };
        2.0 * x
    }

    /// Number of points.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether the rule is empty. Never true for a rule built by [`GaussHermite::new`].
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Integrate a callable against the weight: `sum_i w_i f(y_i)`.
    pub fn integrate<G: Fn(F) -> F>(&self, f: G) -> F {
        let mut s = F::ZERO;
        for (y, w) in self.nodes.iter().zip(self.weights.iter()) {
            s += *w * f(*y);
        }
        s
    }
}

/// The exact moment `int_R y^{2k} exp(-y^2/4) dy = (2k-1)!! sqrt(pi) 2^{k+1}`.
///
/// Odd moments vanish by symmetry. Present so the quadrature can be tested against the truth
/// rather than against a second quadrature.
pub fn exact_even_moment(k: usize) -> f64 {
    let mut df = 1.0_f64; // (2k-1)!!
    let mut j = 2 * k as i64 - 1;
    while j > 1 {
        df *= j as f64;
        j -= 2;
    }
    df * std::f64::consts::PI.sqrt() * 2.0_f64.powi(k as i32 + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rule integrates every polynomial of degree at most `2m - 1` exactly. This is the
    /// property the whole crate rests on: it is what makes the matrix elements of a polynomial
    /// profile exact, so that truncation is the only error left in a spectral discretisation.
    #[test]
    fn moments_exact_to_degree_2m_minus_1() {
        for m in [4_usize, 8, 16, 32] {
            let gh = GaussHermite::<f64>::new(m);
            for k in 0..m {
                if 2 * k > 2 * m - 1 {
                    continue;
                }
                let got = gh.integrate(|y| y.powi(2 * k as i32));
                let want = exact_even_moment(k);
                assert!(
                    (got - want).abs() <= 1e-11 * want.abs(),
                    "m={m} moment 2k={} got {got:e} want {want:e}",
                    2 * k
                );
            }
        }
    }

    /// Odd moments vanish, because the nodes and weights are symmetric about zero.
    ///
    /// Measured against the size of the terms being cancelled, not against an absolute floor: the
    /// outermost node of a 24-point rule sits near 11, so a degree-13 integrand carries terms of
    /// order `1e13` and a cancellation to `1e-10` absolute is exact to every digit available.
    #[test]
    fn odd_moments_vanish() {
        let gh = GaussHermite::<f64>::new(24);
        for k in 0..12 {
            let p = 2 * k + 1;
            let got = gh.integrate(|y| y.powi(p));
            let scale = gh.integrate(|y| y.abs().powi(p));
            assert!(
                got.abs() <= 1e-13 * scale,
                "odd moment {p} was {got:e} against a term scale of {scale:e}"
            );
        }
    }

    /// Weights are positive and sum to the total mass `int exp(-y^2/4) dy = 2 sqrt(pi)`.
    #[test]
    fn weights_positive_and_sum_to_total_mass() {
        for m in [1_usize, 2, 5, 16, 40] {
            let gh = GaussHermite::<f64>::new(m);
            assert!(
                gh.weights.iter().all(|w| *w > 0.0),
                "m={m} has a non-positive weight"
            );
            let s: f64 = gh.weights.iter().sum();
            let want = 2.0 * std::f64::consts::PI.sqrt();
            assert!(
                (s - want).abs() < 1e-12 * want,
                "m={m} mass {s} want {want}"
            );
        }
    }

    /// Nodes are symmetric and strictly ordered, which is the cheapest way to catch a Newton
    /// iteration that has converged twice onto the same root.
    #[test]
    fn nodes_symmetric_and_distinct() {
        for m in [7_usize, 16, 33] {
            let gh = GaussHermite::<f64>::new(m);
            for i in 0..m {
                assert!(
                    (gh.nodes[i] + gh.nodes[m - 1 - i]).abs() < 1e-12,
                    "m={m} node {i} not symmetric"
                );
            }
            for i in 1..m {
                assert!(
                    gh.nodes[i] - gh.nodes[i - 1] > 1e-8,
                    "m={m} nodes {} and {i} coincide at {}",
                    i - 1,
                    gh.nodes[i]
                );
            }
        }
    }

    /// The nodes really are the roots of `phi_m`, measured as a distance in `y` rather than as a
    /// value of `phi_m`.
    ///
    /// The two are not the same test. Near the outermost node `phi_m` has a derivative of order
    /// `1e5`, so a node correct to machine precision still evaluates to `1e-10`. The quantity that
    /// says how far the node is from the root is the Newton residual `phi_m / phi_m'`, and that is
    /// what a quadrature rule's accuracy actually depends on.
    #[test]
    fn nodes_are_roots_of_phi_m() {
        let m = 20;
        let gh = GaussHermite::<f64>::new(m);
        for y in &gh.nodes {
            let phi = orthonormal_values::<f64>(*y, m);
            let dp = orthonormal_derivative::<f64>(&phi, m);
            let residual = (phi[m] / dp).abs();
            assert!(
                residual < 1e-12 * y.abs().max(1.0),
                "node {y} is {residual:e} away from a root of phi_{m}"
            );
        }
    }
}
