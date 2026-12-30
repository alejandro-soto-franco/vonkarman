//! Hermite spectral basis and the Ornstein-Uhlenbeck diagonal, for Navier-Stokes in similarity
//! variables.
//!
//! # Why this crate exists
//!
//! The rest of vonkarman marches the initial-value problem on the periodic torus, where the
//! Laplacian is diagonal in Fourier and ETD-RK4 can treat the linear part exactly. That is the
//! right architecture and the wrong domain for one question: a self-similar or discretely
//! self-similar blow-up profile is not a trajectory of the initial-value problem, and it does not
//! live on a torus.
//!
//! Change to similarity variables,
//!
//! ```text
//!     y = x / sqrt(2 (T - t)),      tau = -log(T - t),
//!     u(x, t) = (2 (T - t))^{-1/2} U(y, tau),
//! ```
//!
//! and the equation on `R^3` acquires the Ornstein-Uhlenbeck operator
//!
//! ```text
//!     L_G = Lap - (1/2) y . grad - 1
//! ```
//!
//! in place of the Laplacian, self-adjoint on `L^2(R^3, G dy)` with the Gaussian weight
//! `G(y) = exp(-|y|^2 / 4)`.
//!
//! **`L_G` is diagonal in the Hermite basis exactly as the Laplacian is diagonal in Fourier on the
//! torus.** Its eigenvalues are `-|n|/2 - 1` on the product basis, so the exponential integrator
//! needs a diagonal linear part and it gets one, and the entire ETD-RK4 architecture carries over
//! without structural change. The single primitive that has no Fourier analogue is the transform
//! itself: Gauss-Hermite quadrature has no cuFFT behind it. That primitive is what this crate is.
//!
//! # What a profile search needs from here
//!
//! An exactly self-similar profile is an *equilibrium* of the rescaled flow and a discretely
//! self-similar profile is a *closed orbit* of it, of period `2 log lambda` in `tau`. Backward
//! exactly self-similar blow-up is closed in the literature and the discretely self-similar case is
//! open, so the object worth converging on is a periodic orbit, which means a Poincare return map
//! on a normalisation section rather than relaxation to a fixed point. This crate supplies the
//! basis, the quadrature and the diagonal; the return map is the layer above it.
//!
//! One constraint that belongs here rather than in the solver: the surviving profiles decay like
//! `|y|^{-1}` and no faster, since anything faster lies in `L^3` and is excluded. The Gaussian
//! weight accommodates that tail, `int |y|^{-2} G dy = 4 pi^{3/2}`, so the space is the right one,
//! but a truncation that assumes rapid decay will resolve the wrong profiles.
//!
//! # Layout
//!
//! - [`quadrature`] Gauss-Hermite nodes and weights for the weight `exp(-y^2/4)`.
//! - [`basis`] the orthonormal Hermite basis and the transform between nodal and modal values.
//! - [`ou`] the Ornstein-Uhlenbeck eigenvalues and the ETD coefficients built on them.

pub mod basis;
pub mod ou;
pub mod quadrature;

pub use basis::HermiteBasis;
pub use ou::{OuDiagonal, ou_eigenvalue_1d, ou_eigenvalue_3d};
pub use quadrature::GaussHermite;
