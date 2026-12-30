//! Vortex-line frame invariants and the integral functionals built from them.
//!
//! Ported from the Julia reference `~/leray/scripts/29_integral_functionals.jl`:
//! `jet2` (lines 176-186), `invariants` (lines 191-200), `jetg` / `second`
//! (lines 202-209), `ampgrad` (line 213) and `ampatoms` (lines 217-220). The
//! index conventions of the port match the reference exactly:
//!
//! - `d[i][j] = d_j om_i`, so `D' * V` of the reference is `w[l] = om . d_l om`;
//! - `e[i][j][l] = d_j d_l om_i`;
//! - `b[i][j] = d_j xi_i`, so `c = B xi` is `(xi . Grad) xi`, the arclength
//!   derivative of the direction along its own integral curve.
//!
//! # Quantities
//!
//! With `om = curl u`, `rho = |om|`, `xi = om/rho`, `B = Grad xi`, `c = B xi`,
//! `kappa = |c|`, `n = c/kappa` and `m = Grad log rho`, the nine weight-0 atoms
//! all sit at length dimension -1:
//!
//! | atom | definition | meaning |
//! |---|---|---|
//! | `theta` | `tr B` | expansion of the vortex-line congruence |
//! | `tw` | `xi . curl xi` | twist |
//! | `kappa` | `\|B xi\|` | geodesic curvature of the vortex line |
//! | `sigma` | `\|S2\|` | shear, `S2` the trace-free symmetric transverse part of `B` |
//! | `mu1` | `(c . S2 c)/kappa^2` | shear aligned with the normal |
//! | `mu2` | `((xi x c) . S2 c)/kappa^2` | shear aligned with the binormal |
//! | `tau` | `((xi x c) . g)/kappa^2` | second order, `g = (xi . Grad) c` |
//! | `chi` | `(c . g)/kappa^2` | second order |
//! | `a` | `n . m` | amplitude gradient along the normal |
//! | `b` | `(xi x n) . m` | amplitude gradient along the binormal |
//!
//! The longitudinal amplitude component is not free: `div om = 0` forces
//! `xi . m = -theta`, and [`CurvatureDiagnostics::div_residual`] measures that
//! identity rather than assuming it.
//!
//! # Integral functionals
//!
//! All of them sit at length dimension 0 on `R^3`, weighted by the flux measure
//! `rho dV = dPhi ds`:
//!
//! ```text
//! K   = Int rho kappa dx        the critical curvature-magnitude quantity
//! A   = Int rho a dx,  Bf = Int rho b dx
//! Th  = Int rho theta dx,  Tw = Int rho tw dx
//! Mu1, Mu2, Ta, Ch              the same against mu1, mu2, tau, chi
//! L32 = Int rho^{3/2} dx        the critical Lebesgue norm
//! R   = K / L32^{2/3}           amplitude weight 0, hence scale invariant
//! ```
//!
//! `R` is exactly invariant under `om -> c om`, and `K` and `L32` are each
//! invariant under `u -> lambda u(lambda x)` on `R^3`. On `T^3` an integer
//! rescaling tiles `lambda^3` copies of the structure into the same box, so both
//! pick up a factor `lambda^3` there and `R` picks up `lambda`. The tests check
//! the `lambda^3` scaling of each piece, which is the sharp statement of length
//! dimension 0, and the exact `c`-invariance of `R`.
//!
//! # Derivatives
//!
//! Every derivative here is spectral. `om` is band-limited, so `Grad om` and
//! `Grad^2 om` are exact; `xi` is not band-limited, and its jets are built from
//! the jets of `om` by the quotient rule rather than by differentiating `xi`
//! itself. No finite-difference path exists in this module: the second-order
//! difference route recovers only about 0.36 of the true transverse dissipation
//! at n = 64, which is large enough to invert a sign.

use ndarray::Array3;
use num_complex::Complex;
use rayon::prelude::*;
use serde::Serialize;
use vonkarman_core::field::GridSpec;
use vonkarman_core::spectral_ops::SpectralOps;
use vonkarman_fft::{FftBackend, NdrustfftBackend};

/// A 3-vector in physical space.
pub type Vec3 = [f64; 3];
/// A rank-2 tensor, indexed `t[i][j]`.
pub type Mat3 = [[f64; 3]; 3];
/// A rank-3 tensor, indexed `t[i][j][l]`.
pub type Ten3 = [[[f64; 3]; 3]; 3];

/// Denormal floor. Present only so a division cannot produce an infinity from an
/// exactly zero denominator; it is never a physical regulariser. The near-null
/// and near-inflection volume fractions in [`CurvatureDiagnostics`] are the
/// reported measure of how much of the domain sits where the divisions are soft.
const TINY: f64 = 1e-300;

/// Below this norm the unit direction does not exist in double precision: it is
/// `sqrt(f64::MIN_POSITIVE)`, the largest value whose SQUARE is still normal, so
/// every division by `n` or `n^2` above it is representable. Points below it are
/// counted by `null_frac_floor` and contribute zero geometry.
const NORM_FLOOR: f64 = 1.491_668_146_240_041_3e-154;

/// The six index pairs `(j, l)` of a symmetric rank-2 slot, in the packing order
/// used by the Hessian batch: `(0,0) (0,1) (0,2) (1,1) (1,2) (2,2)`.
const PAIRS: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];

/// Position of the pair `(j, l)` inside [`PAIRS`], for either ordering.
#[inline]
fn pair_index(j: usize, l: usize) -> usize {
    let (a, b) = if j <= l { (j, l) } else { (l, j) };
    match (a, b) {
        (0, 0) => 0,
        (0, 1) => 1,
        (0, 2) => 2,
        (1, 1) => 3,
        (1, 2) => 4,
        _ => 5,
    }
}

#[inline]
fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm(a: Vec3) -> f64 {
    dot(a, a).sqrt()
}

/// Curl of a rank-2 tensor read as `t[i][j] = d_j f_i`, so the result is
/// `curl f`. Mirrors `curlof` of the Julia reference (line 126).
#[inline]
pub fn curl_of(t: Mat3) -> Vec3 {
    [t[2][1] - t[1][2], t[0][2] - t[2][0], t[1][0] - t[0][1]]
}

/// Two-jet of the unit direction `xi = v/|v|` from the two-jet of `v`.
///
/// Given `v`, `d[i][j] = d_j v_i` and `e[i][j][l] = d_j d_l v_i`, returns
/// `(xi, b, c2)` with `b[i][j] = d_j xi_i` and `c2[i][k][l] = d_k d_l xi_i`,
/// by the quotient rule applied twice. This is `jet2` of
/// `~/leray/scripts/29_integral_functionals.jl`, lines 176-186.
///
/// The reference writes the second jet over `n^3` and `n^5`. Those powers
/// UNDERFLOW to zero long before `n` does, so a point where the transform
/// returns an exactly zero `om` (which happens in the far tail of a compactly
/// supported field) yields a division by zero and poisons the whole integral
/// with a NaN. The algebra below is the same expression regrouped over `n` and
/// `n^2` using `wn = D' xi` and `exi = E xi`, which is exact and cannot
/// underflow above `n ~ 1e-154`:
///
/// ```text
/// b[i][j]     = (d[i][j] - xi_i wn_j) / n
/// c2[i][k][l] = (e[i][k][l] - xi_i exi[k][l]) / n
///             + (3 xi_i wn_k wn_l - d[i][k] wn_l - d[i][l] wn_k - xi_i q[k][l]) / n^2
/// ```
///
/// with `q[k][l] = sum_j d[j][k] d[j][l]`.
///
/// Below [`NORM_FLOOR`] the direction does not exist and the geometry is
/// returned as zero rather than as an infinity. Nothing else is clipped; the
/// caller reports the volume fraction that lands there.
pub fn jet2(v: Vec3, d: Mat3, e: Ten3) -> (Vec3, Mat3, Ten3) {
    let n = norm(v);
    if n < NORM_FLOOR {
        return ([1.0, 0.0, 0.0], [[0.0; 3]; 3], [[[0.0; 3]; 3]; 3]);
    }
    let xi = [v[0] / n, v[1] / n, v[2] / n];
    // wn[l] = sum_j d[j][l] xi[j] = d_l |v|.
    let mut wn = [0.0; 3];
    for l in 0..3 {
        let mut s = 0.0;
        for j in 0..3 {
            s += d[j][l] * xi[j];
        }
        wn[l] = s;
    }
    let mut b = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            b[i][j] = (d[i][j] - xi[i] * wn[j]) / n;
        }
    }
    let mut exi = [[0.0; 3]; 3];
    let mut q = [[0.0; 3]; 3];
    for k in 0..3 {
        for l in 0..3 {
            let mut se = 0.0;
            let mut sq = 0.0;
            for j in 0..3 {
                se += e[j][k][l] * xi[j];
                sq += d[j][k] * d[j][l];
            }
            exi[k][l] = se;
            q[k][l] = sq;
        }
    }
    let n2 = n * n;
    let mut c2 = [[[0.0; 3]; 3]; 3];
    for i in 0..3 {
        for k in 0..3 {
            for l in 0..3 {
                c2[i][k][l] = (e[i][k][l] - xi[i] * exi[k][l]) / n
                    + (3.0 * xi[i] * wn[k] * wn[l]
                        - d[i][k] * wn[l]
                        - d[i][l] * wn[k]
                        - xi[i] * q[k][l])
                        / n2;
            }
        }
    }
    (xi, b, c2)
}

/// The six optical scalars of the direction congruence.
///
/// Ported verbatim from `invariants` of
/// `~/leray/scripts/29_integral_functionals.jl`, lines 191-200. `s2` is the
/// trace-free symmetric transverse part of `b`, formed by first stripping the
/// longitudinal column `c xi'` and then removing the expansion against the
/// transverse projector `P = I - xi xi'`.
#[derive(Debug, Clone, Copy)]
pub struct Optical {
    /// Expansion `tr B` of the vortex-line congruence.
    pub theta: f64,
    /// Twist `xi . curl xi`.
    pub tw: f64,
    /// Shear magnitude `|S2|` (Frobenius).
    pub sigma: f64,
    /// Geodesic curvature `|B xi|` of the vortex line.
    pub kappa: f64,
    /// `(c . S2 c)/kappa^2`.
    pub mu1: f64,
    /// `((xi x c) . S2 c)/kappa^2`.
    pub mu2: f64,
    /// The arclength derivative `c = B xi`, returned so callers need not rebuild it.
    pub c: Vec3,
}

/// Six optical scalars of `xi` from its first jet. See [`Optical`].
pub fn optical(xi: Vec3, b: Mat3) -> Optical {
    let theta = b[0][0] + b[1][1] + b[2][2];
    let c = [
        b[0][0] * xi[0] + b[0][1] * xi[1] + b[0][2] * xi[2],
        b[1][0] * xi[0] + b[1][1] * xi[1] + b[1][2] * xi[2],
        b[2][0] * xi[0] + b[2][1] * xi[1] + b[2][2] * xi[2],
    ];
    // Bp = B - c xi', then S2 = sym(Bp) - (theta/2) (I - xi xi').
    let mut s2 = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let bp_ij = b[i][j] - c[i] * xi[j];
            let bp_ji = b[j][i] - c[j] * xi[i];
            let p_ij = if i == j { 1.0 } else { 0.0 } - xi[i] * xi[j];
            s2[i][j] = 0.5 * (bp_ij + bp_ji) - 0.5 * theta * p_ij;
        }
    }
    let mut sig2 = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            sig2 += s2[i][j] * s2[i][j];
        }
    }
    let s2c = [
        s2[0][0] * c[0] + s2[0][1] * c[1] + s2[0][2] * c[2],
        s2[1][0] * c[0] + s2[1][1] * c[1] + s2[1][2] * c[2],
        s2[2][0] * c[0] + s2[2][1] * c[1] + s2[2][2] * c[2],
    ];
    let k2 = dot(c, c) + TINY;
    Optical {
        theta,
        tw: dot(xi, curl_of(b)),
        sigma: sig2.sqrt(),
        kappa: k2.sqrt(),
        mu1: dot(c, s2c) / k2,
        mu2: dot(cross(xi, c), s2c) / k2,
        c,
    }
}

/// `g = (xi . Grad) c`, the arclength derivative of the arclength derivative.
///
/// `jetg` of `~/leray/scripts/29_integral_functionals.jl`, lines 202-205:
/// `g_i = C[i][k][l] xi_k xi_l + (B c)_i`.
pub fn jet_g(xi: Vec3, b: Mat3, c2: Ten3) -> Vec3 {
    let c = [
        b[0][0] * xi[0] + b[0][1] * xi[1] + b[0][2] * xi[2],
        b[1][0] * xi[0] + b[1][1] * xi[1] + b[1][2] * xi[2],
        b[2][0] * xi[0] + b[2][1] * xi[1] + b[2][2] * xi[2],
    ];
    let mut g = [0.0; 3];
    for i in 0..3 {
        let mut s = 0.0;
        for k in 0..3 {
            for l in 0..3 {
                s += c2[i][k][l] * xi[k] * xi[l];
            }
        }
        for j in 0..3 {
            s += b[i][j] * c[j];
        }
        g[i] = s;
    }
    g
}

/// Second-order pair `(tau, chi)`, from `second` of
/// `~/leray/scripts/29_integral_functionals.jl`, lines 206-209.
///
/// `tau = ((xi x c) . g)/kappa^2` and `chi = (c . g)/kappa^2`. Both need the
/// second derivative of `xi`, hence the third derivative of `u`.
pub fn second_order(xi: Vec3, b: Mat3, c2: Ten3) -> (f64, f64) {
    let c = [
        b[0][0] * xi[0] + b[0][1] * xi[1] + b[0][2] * xi[2],
        b[1][0] * xi[0] + b[1][1] * xi[1] + b[1][2] * xi[2],
        b[2][0] * xi[0] + b[2][1] * xi[1] + b[2][2] * xi[2],
    ];
    let g = jet_g(xi, b, c2);
    let k2 = dot(c, c) + TINY;
    (dot(cross(xi, c), g) / k2, dot(c, g) / k2)
}

/// `m = Grad log |om|`, with `m_l = (om . d_l om)/|om|^2`.
///
/// `ampgrad` of `~/leray/scripts/29_integral_functionals.jl`, line 213. Length
/// dimension -1, amplitude weight 0, exactly like `kappa`.
pub fn amp_grad(v: Vec3, d: Mat3) -> Vec3 {
    let n = norm(v);
    if n < NORM_FLOOR {
        return [0.0; 3];
    }
    // m_l = (om . d_l om)/|om|^2 = (xi . d_l om)/|om|, one division rather than
    // two, so it cannot underflow where the squared form does.
    let mut m = [0.0; 3];
    for l in 0..3 {
        let mut s = 0.0;
        for j in 0..3 {
            s += d[j][l] * v[j] / n;
        }
        m[l] = s / n;
    }
    m
}

/// Frenet components `(psi, a, b)` of `m` against `(xi, n, xi x n)`.
///
/// `ampatoms` of `~/leray/scripts/29_integral_functionals.jl`, lines 217-220.
/// `psi = xi . m` is forced to `-theta` by `div om = 0`, so only `a` and `b`
/// are new invariants.
pub fn amp_atoms(xi: Vec3, b: Mat3, m: Vec3) -> (f64, f64, f64) {
    let c = [
        b[0][0] * xi[0] + b[0][1] * xi[1] + b[0][2] * xi[2],
        b[1][0] * xi[0] + b[1][1] * xi[1] + b[1][2] * xi[2],
        b[2][0] * xi[0] + b[2][1] * xi[1] + b[2][2] * xi[2],
    ];
    let kap = (dot(c, c) + TINY).sqrt();
    let n = [c[0] / kap, c[1] / kap, c[2] / kap];
    (dot(xi, m), dot(n, m), dot(cross(xi, n), m))
}

/// All ten pointwise invariants at one grid point, plus `psi` for the
/// `div om = 0` check.
#[derive(Debug, Clone, Copy, Default)]
pub struct Atoms {
    /// Expansion `tr B`.
    pub theta: f64,
    /// Twist `xi . curl xi`.
    pub tw: f64,
    /// Geodesic curvature `|B xi|`.
    pub kappa: f64,
    /// Shear magnitude `|S2|`.
    pub sigma: f64,
    /// `(c . S2 c)/kappa^2`.
    pub mu1: f64,
    /// `((xi x c) . S2 c)/kappa^2`.
    pub mu2: f64,
    /// `((xi x c) . g)/kappa^2`, second order.
    pub tau: f64,
    /// `(c . g)/kappa^2`, second order.
    pub chi: f64,
    /// `n . m`.
    pub a: f64,
    /// `(xi x n) . m`.
    pub b: f64,
    /// `xi . m`, which `div om = 0` forces to `-theta`.
    pub psi: f64,
    /// `|om|` at the point.
    pub rho: f64,
}

/// Every atom at one point, from the two-jet of `om`.
///
/// `v = om`, `d[i][j] = d_j om_i`, `e[i][j][l] = d_j d_l om_i`. Mirrors `atoms9`
/// of `~/leray/scripts/29_integral_functionals.jl`, lines 223-229, extended with
/// `sigma`, `psi` and `rho`.
pub fn atoms(v: Vec3, d: Mat3, e: Ten3) -> Atoms {
    let (xi, b, c2) = jet2(v, d, e);
    let o = optical(xi, b);
    let (tau, chi) = second_order(xi, b, c2);
    let m = amp_grad(v, d);
    let (psi, aa, bb) = amp_atoms(xi, b, m);
    Atoms {
        theta: o.theta,
        tw: o.tw,
        kappa: o.kappa,
        sigma: o.sigma,
        mu1: o.mu1,
        mu2: o.mu2,
        tau,
        chi,
        a: aa,
        b: bb,
        psi,
        rho: norm(v),
    }
}

/// The eleven tracked integral functionals, all at length dimension 0 on `R^3`.
///
/// Every one apart from `l32` and `r` is `Int rho X dx` for an atom `X`; the
/// weight `rho` is the flux measure `rho dV = dPhi ds`, which is the only
/// transversal measure the vorticity equation supplies, so these are flux
/// averages of line densities rather than arbitrary volume integrals.
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct Functionals {
    /// `K = Int rho kappa dx`, the critical curvature-magnitude quantity.
    pub k: f64,
    /// `A = Int rho a dx`.
    pub a: f64,
    /// `Bf = Int rho b dx`.
    pub bf: f64,
    /// `Th = Int rho theta dx`.
    pub th: f64,
    /// `Tw = Int rho tw dx`.
    pub tw: f64,
    /// `Mu1 = Int rho mu1 dx`.
    pub mu1: f64,
    /// `Mu2 = Int rho mu2 dx`.
    pub mu2: f64,
    /// `Ta = Int rho tau dx`.
    pub ta: f64,
    /// `Ch = Int rho chi dx`.
    pub ch: f64,
    /// `L32 = Int rho^{3/2} dx`, the critical Lebesgue norm.
    pub l32: f64,
    /// `R = K / L32^{2/3}`, amplitude weight 0.
    pub r: f64,
}

impl Functionals {
    /// The eleven values in the column order of the CSV, for the linear algebra
    /// of the affine split.
    pub fn as_array(&self) -> [f64; 11] {
        [
            self.k, self.a, self.bf, self.th, self.tw, self.mu1, self.mu2, self.ta, self.ch,
            self.l32, self.r,
        ]
    }

    /// Componentwise `(self - other) / (2 h)`, the central difference used to read
    /// a directional derivative of the whole family at once. `r` is nonlinear in
    /// the others, so its difference is the derivative of the ratio and not the
    /// ratio of derivatives, which is what is wanted.
    pub fn central_difference(&self, other: &Functionals, h: f64) -> Functionals {
        let inv = 1.0 / (2.0 * h);
        Functionals {
            k: (self.k - other.k) * inv,
            a: (self.a - other.a) * inv,
            bf: (self.bf - other.bf) * inv,
            th: (self.th - other.th) * inv,
            tw: (self.tw - other.tw) * inv,
            mu1: (self.mu1 - other.mu1) * inv,
            mu2: (self.mu2 - other.mu2) * inv,
            ta: (self.ta - other.ta) * inv,
            ch: (self.ch - other.ch) * inv,
            l32: (self.l32 - other.l32) * inv,
            r: (self.r - other.r) * inv,
        }
    }
}

/// Per-step curvature diagnostics: the functionals, the near-null and
/// near-inflection accounting, the `div om = 0` residual, and the resolution
/// margin of the third derivative.
#[derive(Debug, Clone, Serialize)]
pub struct CurvatureDiagnostics {
    /// Simulation time.
    pub time: f64,
    /// Step counter.
    pub step: u64,
    /// Kinematic viscosity, so the file is self-contained.
    pub nu: f64,
    /// The eleven tracked functionals.
    pub f: Functionals,
    /// `Int rho dx`, the total flux-length measure, denominator of the
    /// flux-weighted means.
    pub flux_len: f64,
    /// Flux-weighted mean curvature `K / Int rho dx`, the natural curvature scale
    /// of the state.
    pub kappa_flux_mean: f64,
    /// Kinetic energy `(1/2) Int |u|^2 dx`.
    pub energy: f64,
    /// Enstrophy `(1/2) Int |om|^2 dx`.
    pub enstrophy: f64,
    /// Helicity `Int u . om dx`.
    pub helicity: f64,
    /// Enstrophy production `Int om . S om dx`.
    pub production: f64,
    /// Energy dissipation `nu Int |om|^2 dx`.
    pub dissipation: f64,
    /// `max |om|`.
    pub rho_max: f64,
    /// Volume fraction where `rho < 0.1 max rho`.
    pub null_frac_10: f64,
    /// Volume fraction where `rho < 0.01 max rho`.
    pub null_frac_1: f64,
    /// Volume fraction where `rho < 1e-12 max rho`, at which the direction field
    /// is numerically undefined.
    pub null_frac_floor: f64,
    /// Fraction of `K` coming from `rho < 0.1 max rho`.
    pub k_frac_null_10: f64,
    /// Fraction of `K` coming from `rho < 0.01 max rho`.
    pub k_frac_null_1: f64,
    /// Volume fraction where `kappa < 1e-3 k_nyq`, `k_nyq = pi/dx` the largest
    /// resolvable wavenumber. A curvature this small is unresolvable as a bend.
    pub infl_frac_res: f64,
    /// Volume fraction where `kappa < 1e-8 k_nyq`, at which the principal normal
    /// is numerically undefined.
    pub infl_frac_floor: f64,
    /// Relative residual of `xi . m + theta = 0` over the points above the null
    /// floor: `rms(psi + theta) / rms(theta)`. This is `div om = 0` and it is the
    /// sharpest single check on the jet pipeline.
    pub div_residual: f64,
    /// Fraction of `sum |k|^2 |om_hat|^2` in the top octave `|k| > k_max/2`. The
    /// resolution margin of the FIRST derivative.
    pub tail_frac_d1: f64,
    /// Fraction of `sum |k|^6 |om_hat|^2` in the top octave. The resolution margin
    /// of the THIRD derivative, which amplifies the spectral tail by `|k|^4`
    /// relative to the first and is the binding constraint on `tau` and `chi`.
    pub tail_frac_d3: f64,
}

/// Column names of [`CurvatureDiagnostics::csv_row`].
pub fn csv_header() -> &'static str {
    "step,time,nu,K,A,Bf,Th,Tw,Mu1,Mu2,Ta,Ch,L32,R,\
flux_len,kappa_flux_mean,energy,enstrophy,helicity,production,dissipation,\
rho_max,null_frac_10,null_frac_1,null_frac_floor,k_frac_null_10,k_frac_null_1,\
infl_frac_res,infl_frac_floor,div_residual,tail_frac_d1,tail_frac_d3"
}

impl CurvatureDiagnostics {
    /// One CSV row matching [`csv_header`], with no trailing newline.
    pub fn csv_row(&self) -> String {
        format!(
            "{},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},\
{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},\
{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e}",
            self.step,
            self.time,
            self.nu,
            self.f.k,
            self.f.a,
            self.f.bf,
            self.f.th,
            self.f.tw,
            self.f.mu1,
            self.f.mu2,
            self.f.ta,
            self.f.ch,
            self.f.l32,
            self.f.r,
            self.flux_len,
            self.kappa_flux_mean,
            self.energy,
            self.enstrophy,
            self.helicity,
            self.production,
            self.dissipation,
            self.rho_max,
            self.null_frac_10,
            self.null_frac_1,
            self.null_frac_floor,
            self.k_frac_null_10,
            self.k_frac_null_1,
            self.infl_frac_res,
            self.infl_frac_floor,
            self.div_residual,
            self.tail_frac_d1,
            self.tail_frac_d3,
        )
    }
}

/// Inverse-transform a batch of spectral arrays in parallel, one cheap backend per
/// task. Mirrors the batching in `vonkarman_periodic::solver::frame_diagnostics_uhat`.
fn par_c2r(inputs: Vec<Array3<Complex<f64>>>, grid: &GridSpec) -> Vec<Array3<f64>> {
    let pshape = (grid.nx, grid.ny, grid.nz);
    inputs
        .into_par_iter()
        .map(|inp| {
            let local = NdrustfftBackend::new(grid.nx, grid.ny, grid.nz);
            let mut out = Array3::<f64>::zeros(pshape);
            local.c2r_3d(&inp, &mut out);
            out
        })
        .collect()
}

/// `i k_j a_hat`, the spectral first derivative along axis `j`.
fn deriv_hat(
    a_hat: &Array3<Complex<f64>>,
    j: usize,
    ops: &SpectralOps<f64>,
    grid: &GridSpec,
) -> Array3<Complex<f64>> {
    let (snx, sny, snz) = grid.spectral_shape();
    let mut d = Array3::from_elem((snx, sny, snz), Complex { re: 0.0, im: 0.0 });
    for ix in 0..snx {
        for iy in 0..sny {
            for iz in 0..snz {
                let k = match j {
                    0 => ops.kx[ix],
                    1 => ops.ky[iy],
                    _ => ops.kz[iz],
                };
                let a = a_hat[[ix, iy, iz]];
                d[[ix, iy, iz]] = Complex {
                    re: -k * a.im,
                    im: k * a.re,
                };
            }
        }
    }
    d
}

/// `-k_j k_l a_hat`, the spectral second derivative along axes `j` and `l`, built
/// directly from its symbol rather than by composing two first derivatives.
fn deriv2_hat(
    a_hat: &Array3<Complex<f64>>,
    j: usize,
    l: usize,
    ops: &SpectralOps<f64>,
    grid: &GridSpec,
) -> Array3<Complex<f64>> {
    let (snx, sny, snz) = grid.spectral_shape();
    let mut d = Array3::from_elem((snx, sny, snz), Complex { re: 0.0, im: 0.0 });
    for ix in 0..snx {
        for iy in 0..sny {
            for iz in 0..snz {
                let kj = match j {
                    0 => ops.kx[ix],
                    1 => ops.ky[iy],
                    _ => ops.kz[iz],
                };
                let kl = match l {
                    0 => ops.kx[ix],
                    1 => ops.ky[iy],
                    _ => ops.kz[iz],
                };
                let m = -kj * kl;
                let a = a_hat[[ix, iy, iz]];
                d[[ix, iy, iz]] = Complex {
                    re: m * a.re,
                    im: m * a.im,
                };
            }
        }
    }
    d
}

/// The 30 physical arrays the atoms need: `om` (3), `d_j om_i` (9) and the six
/// independent `d_j d_l om_i` per component (18).
struct Jets {
    phys: Vec<Array3<f64>>,
}

/// Contiguous views of a [`Jets`] batch, so the inner loop indexes flat slices
/// instead of re-deriving the layout at every point.
struct JetSlices<'a> {
    s: Vec<&'a [f64]>,
}

impl Jets {
    fn slices(&self) -> JetSlices<'_> {
        JetSlices {
            s: self
                .phys
                .iter()
                .map(|a| a.as_slice().expect("jet arrays are standard layout"))
                .collect(),
        }
    }
}

impl JetSlices<'_> {
    #[inline]
    fn v(&self, idx: usize) -> Vec3 {
        [self.s[0][idx], self.s[1][idx], self.s[2][idx]]
    }
}

/// Build the two-jet of `om` from `om_hat` by 30 spectral transforms.
fn build_jets(
    omega_hat: &[Array3<Complex<f64>>; 3],
    ops: &SpectralOps<f64>,
    grid: &GridSpec,
) -> Jets {
    let mut batch: Vec<Array3<Complex<f64>>> = Vec::with_capacity(30);
    for c in 0..3 {
        batch.push(omega_hat[c].clone());
    }
    for i in 0..3 {
        for j in 0..3 {
            batch.push(deriv_hat(&omega_hat[i], j, ops, grid));
        }
    }
    for i in 0..3 {
        for &(j, l) in PAIRS.iter() {
            batch.push(deriv2_hat(&omega_hat[i], j, l, ops, grid));
        }
    }
    Jets {
        phys: par_c2r(batch, grid),
    }
}

/// Per-point tensors from the jet batch at linear index `idx`.
#[inline]
fn point_tensors(jets: &JetSlices<'_>, idx: usize) -> (Vec3, Mat3, Ten3) {
    let v = jets.v(idx);
    let mut d = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            d[i][j] = jets.s[3 + i * 3 + j][idx];
        }
    }
    let mut e = [[[0.0; 3]; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for l in 0..3 {
                e[i][j][l] = jets.s[12 + i * 6 + pair_index(j, l)][idx];
            }
        }
    }
    (v, d, e)
}

/// Running sums of the flux-weighted densities over the grid.
#[derive(Debug, Clone, Copy, Default)]
struct Acc {
    rho_kappa: f64,
    rho_a: f64,
    rho_b: f64,
    rho_theta: f64,
    rho_tw: f64,
    rho_mu1: f64,
    rho_mu2: f64,
    rho_tau: f64,
    rho_chi: f64,
    rho32: f64,
    rho: f64,
    rho_kappa_lo10: f64,
    rho_kappa_lo1: f64,
    n_lo10: f64,
    n_lo1: f64,
    n_floor: f64,
    n_infl_res: f64,
    n_infl_floor: f64,
    div_num: f64,
    div_den: f64,
}

impl Acc {
    fn merge(mut self, o: Acc) -> Acc {
        self.rho_kappa += o.rho_kappa;
        self.rho_a += o.rho_a;
        self.rho_b += o.rho_b;
        self.rho_theta += o.rho_theta;
        self.rho_tw += o.rho_tw;
        self.rho_mu1 += o.rho_mu1;
        self.rho_mu2 += o.rho_mu2;
        self.rho_tau += o.rho_tau;
        self.rho_chi += o.rho_chi;
        self.rho32 += o.rho32;
        self.rho += o.rho;
        self.rho_kappa_lo10 += o.rho_kappa_lo10;
        self.rho_kappa_lo1 += o.rho_kappa_lo1;
        self.n_lo10 += o.n_lo10;
        self.n_lo1 += o.n_lo1;
        self.n_floor += o.n_floor;
        self.n_infl_res += o.n_infl_res;
        self.n_infl_floor += o.n_infl_floor;
        self.div_num += o.div_num;
        self.div_den += o.div_den;
        self
    }
}

/// Accumulate every flux-weighted density and every near-null count in one pass.
fn accumulate(
    jets: &JetSlices<'_>,
    npts: usize,
    rho_max: f64,
    kappa_res: f64,
    kappa_floor: f64,
) -> Acc {
    let rho_floor = 1e-12 * rho_max;
    let lo10 = 0.1 * rho_max;
    let lo1 = 0.01 * rho_max;
    (0..npts)
        .into_par_iter()
        .fold(Acc::default, |mut acc, idx| {
            let (v, d, e) = point_tensors(jets, idx);
            let at = atoms(v, d, e);
            let rho = at.rho;
            let rk = rho * at.kappa;
            acc.rho_kappa += rk;
            acc.rho_a += rho * at.a;
            acc.rho_b += rho * at.b;
            acc.rho_theta += rho * at.theta;
            acc.rho_tw += rho * at.tw;
            acc.rho_mu1 += rho * at.mu1;
            acc.rho_mu2 += rho * at.mu2;
            acc.rho_tau += rho * at.tau;
            acc.rho_chi += rho * at.chi;
            acc.rho32 += rho * rho.sqrt();
            acc.rho += rho;
            if rho < lo10 {
                acc.n_lo10 += 1.0;
                acc.rho_kappa_lo10 += rk;
            }
            if rho < lo1 {
                acc.n_lo1 += 1.0;
                acc.rho_kappa_lo1 += rk;
            }
            if rho < rho_floor {
                acc.n_floor += 1.0;
            }
            if at.kappa < kappa_res {
                acc.n_infl_res += 1.0;
            }
            if at.kappa < kappa_floor {
                acc.n_infl_floor += 1.0;
            }
            // div om = 0 forces psi = -theta. Measured only where the direction
            // field is defined; below the floor xi is numerically meaningless and
            // the identity says nothing.
            if rho >= rho_floor {
                let r = at.psi + at.theta;
                acc.div_num += r * r;
                acc.div_den += at.theta * at.theta;
            }
            acc
        })
        .reduce(Acc::default, Acc::merge)
}

/// Every pointwise invariant on the whole grid, in row-major linear index order.
///
/// Costs the same 30 inverse transforms as [`functionals`] and allocates one
/// [`Atoms`] per grid point, so it is a validation and post-processing entry point
/// rather than a per-step diagnostic. Its per-point values are exactly the ones the
/// integrals are formed from, so a pointwise check against an analytic jet checks
/// the integrals too.
pub fn atoms_field(
    omega_hat: &[Array3<Complex<f64>>; 3],
    ops: &SpectralOps<f64>,
    grid: &GridSpec,
) -> Vec<Atoms> {
    let jets = build_jets(omega_hat, ops, grid);
    let js = jets.slices();
    (0..grid.total_points())
        .into_par_iter()
        .map(|idx| {
            let (v, d, e) = point_tensors(&js, idx);
            atoms(v, d, e)
        })
        .collect()
}

/// Near-null and near-inflection accounting, reported rather than regularised.
///
/// The programme's central open question is what happens at the vorticity nulls,
/// so how much of the domain sits near one, and how much of `K` comes from there,
/// are first-class outputs. An ensemble verdict on `K` is suspect exactly to the
/// extent that `k_frac_null_1` is large.
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct Fractions {
    /// `max |om|`.
    pub rho_max: f64,
    /// `Int rho dx`, the total flux-length measure.
    pub flux_len: f64,
    /// Volume fraction where `rho < 0.1 max rho`.
    pub null_frac_10: f64,
    /// Volume fraction where `rho < 0.01 max rho`.
    pub null_frac_1: f64,
    /// Volume fraction where `rho` is below the double-precision direction floor.
    pub null_frac_floor: f64,
    /// Fraction of `K` coming from `rho < 0.1 max rho`.
    pub k_frac_null_10: f64,
    /// Fraction of `K` coming from `rho < 0.01 max rho`.
    pub k_frac_null_1: f64,
    /// Volume fraction where `kappa < 1e-3 k_nyq`, `k_nyq = pi/dx`. A bend this
    /// gentle is below the resolution of the grid.
    pub infl_frac_res: f64,
    /// Volume fraction where `kappa < 1e-8 k_nyq`, at which the principal normal
    /// is numerically undefined and `mu1`, `mu2`, `tau`, `chi`, `a` and `b` are
    /// meaningless.
    pub infl_frac_floor: f64,
    /// `rms(xi . m + theta) / rms(theta)` over the points above the null floor.
    /// This is `div om = 0`.
    pub div_residual: f64,
}

/// The eleven integral functionals and the near-null accounting from a spectral
/// vorticity state.
///
/// Costs 30 inverse transforms plus the pointwise algebra. `omega_hat` must be
/// divergence-free; nothing here projects it, and [`Fractions::div_residual`] is
/// what says whether it was.
pub fn functionals_and_fractions(
    omega_hat: &[Array3<Complex<f64>>; 3],
    ops: &SpectralOps<f64>,
    grid: &GridSpec,
) -> (Functionals, Fractions) {
    let jets = build_jets(omega_hat, ops, grid);
    let js = jets.slices();
    let npts = grid.total_points();
    let rho_max = max_rho(&js, npts);
    let dx = grid.dx().min(grid.dy()).min(grid.dz());
    let k_nyq = std::f64::consts::PI / dx;
    let acc = accumulate(&js, npts, rho_max, 1e-3 * k_nyq, 1e-8 * k_nyq);
    let np = npts as f64;
    let fr = Fractions {
        rho_max,
        flux_len: acc.rho * grid.dv(),
        null_frac_10: acc.n_lo10 / np,
        null_frac_1: acc.n_lo1 / np,
        null_frac_floor: acc.n_floor / np,
        k_frac_null_10: if acc.rho_kappa != 0.0 {
            acc.rho_kappa_lo10 / acc.rho_kappa
        } else {
            f64::NAN
        },
        k_frac_null_1: if acc.rho_kappa != 0.0 {
            acc.rho_kappa_lo1 / acc.rho_kappa
        } else {
            f64::NAN
        },
        infl_frac_res: acc.n_infl_res / np,
        infl_frac_floor: acc.n_infl_floor / np,
        div_residual: if acc.div_den > 0.0 {
            (acc.div_num / acc.div_den).sqrt()
        } else {
            f64::NAN
        },
    };
    (assemble(&acc, grid), fr)
}

/// The eleven integral functionals alone. See [`functionals_and_fractions`].
pub fn functionals(
    omega_hat: &[Array3<Complex<f64>>; 3],
    ops: &SpectralOps<f64>,
    grid: &GridSpec,
) -> Functionals {
    functionals_and_fractions(omega_hat, ops, grid).0
}

/// `max |om|` over the grid.
fn max_rho(jets: &JetSlices<'_>, npts: usize) -> f64 {
    (0..npts)
        .into_par_iter()
        .map(|idx| norm(jets.v(idx)))
        .reduce(|| 0.0, f64::max)
}

/// Turn grid sums into volume integrals: each sum times the cell volume `dv`.
fn assemble(acc: &Acc, grid: &GridSpec) -> Functionals {
    let dv = grid.dv();
    let l32 = acc.rho32 * dv;
    let k = acc.rho_kappa * dv;
    Functionals {
        k,
        a: acc.rho_a * dv,
        bf: acc.rho_b * dv,
        th: acc.rho_theta * dv,
        tw: acc.rho_tw * dv,
        mu1: acc.rho_mu1 * dv,
        mu2: acc.rho_mu2 * dv,
        ta: acc.rho_tau * dv,
        ch: acc.rho_chi * dv,
        l32,
        r: if l32 > 0.0 {
            k / l32.powf(2.0 / 3.0)
        } else {
            f64::NAN
        },
    }
}

/// Fraction of `sum |k|^{2p} |om_hat|^2` sitting in the top octave `|k| > k_max/2`.
///
/// The resolution margin of the `p`-th derivative. A third derivative weights the
/// spectrum by `|k|^6`, four powers more than a first, so a tail that is harmless
/// for `kappa` can dominate `tau` and `chi`.
fn tail_fraction(
    omega_hat: &[Array3<Complex<f64>>; 3],
    ops: &SpectralOps<f64>,
    grid: &GridSpec,
    p: i32,
) -> f64 {
    let (snx, sny, snz) = grid.spectral_shape();
    let nyq = grid.nz / 2;
    let even_nz = grid.nz.is_multiple_of(2);
    let k_max = ops.k_mag_sq.iter().cloned().fold(0.0_f64, f64::max).sqrt();
    let cut2 = 0.25 * k_max * k_max;
    let mut tail = 0.0;
    let mut total = 0.0;
    for ix in 0..snx {
        for iy in 0..sny {
            for iz in 0..snz {
                let weight = if iz == 0 || (even_nz && iz == nyq) {
                    1.0
                } else {
                    2.0
                };
                let k2 = ops.k_mag_sq[[ix, iy, iz]];
                let wk = k2.powi(p);
                let mut e = 0.0;
                for c in 0..3 {
                    let w = omega_hat[c][[ix, iy, iz]];
                    e += w.re * w.re + w.im * w.im;
                }
                let contrib = weight * wk * e;
                total += contrib;
                if k2 > cut2 {
                    tail += contrib;
                }
            }
        }
    }
    if total > 0.0 { tail / total } else { 0.0 }
}

/// Full per-step curvature diagnostics from a spectral velocity state.
///
/// Costs 45 inverse transforms: 30 for the two-jet of `om`, then `u` (3),
/// `Grad u` (9) and `om` again (3) for the energy, helicity and enstrophy
/// production columns. `u_hat` must be divergence-free; nothing here projects it.
pub fn curvature_diagnostics(
    u_hat: &[Array3<Complex<f64>>; 3],
    ops: &SpectralOps<f64>,
    grid: &GridSpec,
    nu: f64,
    time: f64,
    step: u64,
) -> CurvatureDiagnostics {
    let (snx, sny, snz) = grid.spectral_shape();
    let zero = Complex { re: 0.0, im: 0.0 };
    let mut omega_hat: [Array3<Complex<f64>>; 3] =
        std::array::from_fn(|_| Array3::from_elem((snx, sny, snz), zero));
    ops.curl(u_hat, &mut omega_hat);

    let (f, fr) = functionals_and_fractions(&omega_hat, ops, grid);
    let npts = grid.total_points();
    let dv = grid.dv();

    // Velocity and its gradient, for energy, helicity and the enstrophy production.
    let mut batch: Vec<Array3<Complex<f64>>> = Vec::with_capacity(15);
    for c in 0..3 {
        batch.push(u_hat[c].clone());
    }
    for i in 0..3 {
        for j in 0..3 {
            batch.push(deriv_hat(&u_hat[i], j, ops, grid));
        }
    }
    for c in 0..3 {
        batch.push(omega_hat[c].clone());
    }
    let up = par_c2r(batch, grid);
    let om: [&[f64]; 3] = [
        up[12].as_slice().expect("standard layout"),
        up[13].as_slice().expect("standard layout"),
        up[14].as_slice().expect("standard layout"),
    ];
    let uu: [&[f64]; 3] = [
        up[0].as_slice().expect("standard layout"),
        up[1].as_slice().expect("standard layout"),
        up[2].as_slice().expect("standard layout"),
    ];
    let gu: Vec<&[f64]> = (0..9)
        .map(|q| up[3 + q].as_slice().expect("standard layout"))
        .collect();
    let (e2, w2, hel, prod) = (0..npts)
        .into_par_iter()
        .fold(
            || (0.0f64, 0.0f64, 0.0f64, 0.0f64),
            |mut s, idx| {
                let mut ee = 0.0;
                let mut ww = 0.0;
                let mut hh = 0.0;
                for c in 0..3 {
                    ee += uu[c][idx] * uu[c][idx];
                    ww += om[c][idx] * om[c][idx];
                    hh += uu[c][idx] * om[c][idx];
                }
                let mut pp = 0.0;
                for i in 0..3 {
                    for j in 0..3 {
                        let sij = 0.5 * (gu[i * 3 + j][idx] + gu[j * 3 + i][idx]);
                        pp += sij * om[i][idx] * om[j][idx];
                    }
                }
                s.0 += ee;
                s.1 += ww;
                s.2 += hh;
                s.3 += pp;
                s
            },
        )
        .reduce(
            || (0.0, 0.0, 0.0, 0.0),
            |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3),
        );

    CurvatureDiagnostics {
        time,
        step,
        nu,
        f,
        flux_len: fr.flux_len,
        kappa_flux_mean: if fr.flux_len > 0.0 {
            f.k / fr.flux_len
        } else {
            f64::NAN
        },
        energy: 0.5 * e2 * dv,
        enstrophy: 0.5 * w2 * dv,
        helicity: hel * dv,
        production: prod * dv,
        dissipation: nu * w2 * dv,
        rho_max: fr.rho_max,
        null_frac_10: fr.null_frac_10,
        null_frac_1: fr.null_frac_1,
        null_frac_floor: fr.null_frac_floor,
        k_frac_null_10: fr.k_frac_null_10,
        k_frac_null_1: fr.k_frac_null_1,
        infl_frac_res: fr.infl_frac_res,
        infl_frac_floor: fr.infl_frac_floor,
        div_residual: fr.div_residual,
        tail_frac_d1: tail_fraction(&omega_hat, ops, grid, 1),
        tail_frac_d3: tail_fraction(&omega_hat, ops, grid, 3),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic pseudo-random jet, with no structure imposed on it.
    fn sample_jet(seed: u64) -> (Vec3, Mat3, Ten3) {
        let mut st = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let mut next = || {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((st >> 33) as f64 / (1u64 << 31) as f64) - 1.0
        };
        let v = [next(), next(), next()];
        let mut d = [[0.0; 3]; 3];
        for row in d.iter_mut() {
            for x in row.iter_mut() {
                *x = next();
            }
        }
        let mut e = [[[0.0; 3]; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                for l in j..3 {
                    let x = next();
                    e[i][j][l] = x;
                    e[i][l][j] = x;
                }
            }
        }
        (v, d, e)
    }

    #[test]
    fn the_arclength_derivative_is_transverse_to_the_direction() {
        // c = (xi . Grad) xi is orthogonal to xi for any field, since
        // xi . c = (1/2)(xi . Grad)|xi|^2 = 0. That is a property of the
        // NORMALISATION, so it holds on an arbitrary jet and does not need a
        // divergence-free one.
        for seed in 1..6u64 {
            let (v, d, e) = sample_jet(seed);
            let (xi, b, _) = jet2(v, d, e);
            let o = optical(xi, b);
            assert!(
                dot(xi, o.c).abs() < 1e-13 * o.kappa.max(1.0),
                "xi . c = {:.3e} at seed {seed}",
                dot(xi, o.c)
            );
            assert!((norm(xi) - 1.0).abs() < 1e-14);
        }
        // COUNTER-TEST: b that is NOT a jet of a unit vector has no such
        // orthogonality, so the property comes from jet2 and not from the algebra
        // of `optical`.
        let (_, d, _) = sample_jet(9);
        let xi = [1.0, 0.0, 0.0];
        let o = optical(xi, d);
        assert!(
            dot(xi, o.c).abs() > 1e-6,
            "an arbitrary b gave xi . c = {:.3e}",
            dot(xi, o.c)
        );
    }

    #[test]
    fn the_transverse_shear_is_trace_free_and_kills_the_direction() {
        // S2 is built to be the trace-free symmetric TRANSVERSE part of B, so
        // tr S2 = 0 and S2 xi = 0. `optical` returns only its norm, so the check
        // reconstructs it from the same definition and asserts both.
        for seed in 11..16u64 {
            let (v, d, e) = sample_jet(seed);
            let (xi, b, _) = jet2(v, d, e);
            let o = optical(xi, b);
            let mut s2 = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    let bp_ij = b[i][j] - o.c[i] * xi[j];
                    let bp_ji = b[j][i] - o.c[j] * xi[i];
                    let p_ij = if i == j { 1.0 } else { 0.0 } - xi[i] * xi[j];
                    s2[i][j] = 0.5 * (bp_ij + bp_ji) - 0.5 * o.theta * p_ij;
                }
            }
            let tr = s2[0][0] + s2[1][1] + s2[2][2];
            let mut s2xi = [0.0; 3];
            for i in 0..3 {
                for j in 0..3 {
                    s2xi[i] += s2[i][j] * xi[j];
                }
            }
            let scale = o.sigma.max(1.0);
            assert!(tr.abs() < 1e-12 * scale, "tr S2 = {tr:.3e} at seed {seed}");
            assert!(
                norm(s2xi) < 1e-12 * scale,
                "S2 xi = {:.3e} at seed {seed}",
                norm(s2xi)
            );
        }
    }

    #[test]
    fn the_second_jet_is_symmetric_in_its_derivative_slots() {
        // d_k d_l xi_i must be symmetric in (k, l), which the quotient-rule
        // regrouping in jet2 is not obliged to preserve unless it is right.
        for seed in 21..26u64 {
            let (v, d, e) = sample_jet(seed);
            let (_, _, c2) = jet2(v, d, e);
            let mut scale = 0.0f64;
            let mut worst = 0.0f64;
            for i in 0..3 {
                for k in 0..3 {
                    for l in 0..3 {
                        scale = scale.max(c2[i][k][l].abs());
                        worst = worst.max((c2[i][k][l] - c2[i][l][k]).abs());
                    }
                }
            }
            assert!(
                worst < 1e-12 * scale.max(1.0),
                "asymmetry {worst:.3e} against scale {scale:.3e} at seed {seed}"
            );
        }
        // COUNTER-TEST: feeding jet2 an ASYMMETRIC e, which no second derivative can
        // be, produces an asymmetric c2, so the check is reading the input rather
        // than a symmetrisation inside jet2.
        let (v, d, mut e) = sample_jet(31);
        e[0][1][2] += 1.0;
        let (_, _, c2) = jet2(v, d, e);
        assert!((c2[0][1][2] - c2[0][2][1]).abs() > 1e-3);
    }

    #[test]
    fn the_direction_is_undefined_below_the_norm_floor() {
        // An exactly zero om must not produce an infinity. The Julia reference's
        // n^3 and n^5 denominators underflow long before n does, which turned a
        // compactly supported field's far tail into a NaN in the integral.
        let (_, d, e) = sample_jet(41);
        let (xi, b, c2) = jet2([0.0, 0.0, 0.0], d, e);
        assert!(norm(xi).is_finite());
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(b[i][j], 0.0);
                for l in 0..3 {
                    assert_eq!(c2[i][j][l], 0.0);
                }
            }
        }
        let at = atoms([0.0, 0.0, 0.0], d, e);
        assert!(at.kappa.is_finite() && at.rho == 0.0);
        assert!((at.rho * at.kappa).is_finite());
        // COUNTER-TEST: a norm just ABOVE the floor must still produce the real
        // geometry rather than the zeroed one, so the floor is not swallowing
        // ordinary points.
        let tiny = [1e-140, 0.0, 0.0];
        let (_, b2, _) = jet2(tiny, d, e);
        assert!(b2.iter().flatten().any(|x| x.abs() > 0.0));
        assert!(b2.iter().flatten().all(|x| x.is_finite()));
    }
}
