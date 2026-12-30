//! Validation of the vortex-line frame invariants against fields with known answers.
//!
//! Every assertion here is paired with a counter-test: a perturbed form of the same
//! statement that the same check rejects. A check with no counter-test measures
//! nothing.
//!
//! Fields used, and what each one binds:
//!
//! | field | binds |
//! |---|---|
//! | ABC / Beltrami | the whole spectral jet chain, pointwise, against exact analytic derivatives; `tw = lambda` exactly |
//! | straight tube | `kappa = 0` and the near-inflection fraction reporting 1 |
//! | bent tube | the counter-test to the straight tube, at a computed curvature |
//! | vortex ring | `kappa = 1/r` pointwise and `K = 4 pi^2 a^2` in closed form |
//! | random band-limited | `xi . m = -theta`, which is `div om = 0` |
//! | rescaled modes | length dimension 0 of `K` and `L32`, and the exponent 2/3 of `R` |
//! | analytic mode sum | the flux measure `rho dV = dPhi ds`, marched along the lines |

use ndarray::Array3;
use num_complex::Complex;
use std::f64::consts::PI;
use vonkarman_core::field::GridSpec;
use vonkarman_core::spectral_ops::SpectralOps;
use vonkarman_diag::curvature::{
    Mat3, Ten3, Vec3, atoms, atoms_field, curvature_diagnostics, functionals,
    functionals_and_fractions,
};
use vonkarman_fft::{FftBackend, NdrustfftBackend};

/// Transform three physical component arrays to a spectral vector field.
fn to_spectral(f: &[Array3<f64>; 3], grid: &GridSpec) -> [Array3<Complex<f64>>; 3] {
    let backend = NdrustfftBackend::new(grid.nx, grid.ny, grid.nz);
    let (snx, sny, snz) = grid.spectral_shape();
    std::array::from_fn(|c| {
        let mut h = Array3::from_elem((snx, sny, snz), Complex { re: 0.0, im: 0.0 });
        backend.r2c_3d(&f[c], &mut h);
        h
    })
}

/// Physical grid coordinates at index `(i, j, k)`.
fn coords(grid: &GridSpec, i: usize, j: usize, k: usize) -> (f64, f64, f64) {
    (
        i as f64 * grid.dx(),
        j as f64 * grid.dy(),
        k as f64 * grid.dz(),
    )
}

/// Build a physical vector field from a closure.
fn build<F: Fn(f64, f64, f64) -> Vec3 + Sync>(grid: &GridSpec, f: F) -> [Array3<f64>; 3] {
    let shape = (grid.nx, grid.ny, grid.nz);
    let mut out: [Array3<f64>; 3] = std::array::from_fn(|_| Array3::<f64>::zeros(shape));
    for i in 0..grid.nx {
        for j in 0..grid.ny {
            for k in 0..grid.nz {
                let (x, y, z) = coords(grid, i, j, k);
                let v = f(x, y, z);
                for c in 0..3 {
                    out[c][[i, j, k]] = v[c];
                }
            }
        }
    }
    out
}

// =============================================================================
// 1.  ABC / Beltrami: the vortex lines ARE the streamlines
// =============================================================================

/// ABC flow `u = (A sin z + C cos y, B sin x + A cos z, C sin y + B cos x)`, an
/// eigenfunction of curl with `curl u = u`, so `om = u` and `lambda = 1`.
fn abc_u(a: f64, b: f64, c: f64, x: f64, y: f64, z: f64) -> Vec3 {
    [
        a * z.sin() + c * y.cos(),
        b * x.sin() + a * z.cos(),
        c * y.sin() + b * x.cos(),
    ]
}

/// Exact `d_j om_i` for the ABC field, using `om = u`.
fn abc_grad(a: f64, b: f64, c: f64, x: f64, y: f64, z: f64) -> Mat3 {
    let mut d = [[0.0; 3]; 3];
    d[0][1] = -c * y.sin();
    d[0][2] = a * z.cos();
    d[1][0] = b * x.cos();
    d[1][2] = -a * z.sin();
    d[2][0] = -b * x.sin();
    d[2][1] = c * y.cos();
    d
}

/// Exact `d_j d_l om_i` for the ABC field. Every mixed derivative vanishes, since
/// each component depends on one coordinate per term.
fn abc_hess(a: f64, b: f64, c: f64, x: f64, y: f64, z: f64) -> Ten3 {
    let mut e = [[[0.0; 3]; 3]; 3];
    e[0][1][1] = -c * y.cos();
    e[0][2][2] = -a * z.sin();
    e[1][0][0] = -b * x.sin();
    e[1][2][2] = -a * z.cos();
    e[2][0][0] = -b * x.cos();
    e[2][1][1] = -c * y.sin();
    e
}

#[test]
fn abc_atoms_match_the_analytic_jet() {
    let n = 48;
    let grid = GridSpec::cubic(n, 2.0 * PI);
    let ops = SpectralOps::<f64>::new(&grid);
    let (aa, bb, cc) = (1.0, 0.7, 0.5);
    let om = build(&grid, |x, y, z| abc_u(aa, bb, cc, x, y, z));
    let om_hat = to_spectral(&om, &grid);
    let field = atoms_field(&om_hat, &ops, &grid);

    // Sample every 7th point in each direction, skipping the low-|om| shell where
    // the invariants are legitimately stiff.
    let mut worst_kappa = 0.0_f64;
    let mut worst_theta = 0.0_f64;
    let mut worst_tw = 0.0_f64;
    let mut worst_tau = 0.0_f64;
    let mut worst_ab = 0.0_f64;
    let mut sampled = 0usize;
    for i in (0..n).step_by(7) {
        for j in (0..n).step_by(7) {
            for k in (0..n).step_by(7) {
                let (x, y, z) = coords(&grid, i, j, k);
                let v = abc_u(aa, bb, cc, x, y, z);
                let rho = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                if rho < 0.3 {
                    continue;
                }
                let exact = atoms(
                    v,
                    abc_grad(aa, bb, cc, x, y, z),
                    abc_hess(aa, bb, cc, x, y, z),
                );
                let got = field[(i * n + j) * n + k];
                sampled += 1;
                worst_kappa = worst_kappa.max((got.kappa - exact.kappa).abs());
                worst_theta = worst_theta.max((got.theta - exact.theta).abs());
                worst_tw = worst_tw.max((got.tw - exact.tw).abs());
                worst_tau = worst_tau.max((got.tau - exact.tau).abs());
                worst_ab = worst_ab.max((got.a - exact.a).abs().max((got.b - exact.b).abs()));
            }
        }
    }
    assert!(sampled > 100, "too few sampled points: {sampled}");
    println!(
        "ABC worst absolute error over {sampled} points: kappa {worst_kappa:.3e} theta {worst_theta:.3e} \
tw {worst_tw:.3e} tau {worst_tau:.3e} (a,b) {worst_ab:.3e}"
    );
    assert!(worst_kappa < 1e-10, "kappa: {worst_kappa:.3e}");
    assert!(worst_theta < 1e-10, "theta: {worst_theta:.3e}");
    assert!(worst_tw < 1e-10, "tw: {worst_tw:.3e}");
    assert!(worst_tau < 1e-9, "tau: {worst_tau:.3e}");
    assert!(worst_ab < 1e-10, "a/b: {worst_ab:.3e}");
}

#[test]
fn abc_analytic_jet_comparison_rejects_a_perturbed_jet() {
    // COUNTER-TEST for `abc_atoms_match_the_analytic_jet`: nudge one entry of the
    // analytic gradient by one part in a thousand and the same comparison must fail.
    let (aa, bb, cc) = (1.0, 0.7, 0.5);
    let (x, y, z) = (0.9, 2.1, 4.3);
    let v = abc_u(aa, bb, cc, x, y, z);
    let exact = atoms(
        v,
        abc_grad(aa, bb, cc, x, y, z),
        abc_hess(aa, bb, cc, x, y, z),
    );
    let mut bad = abc_grad(aa, bb, cc, x, y, z);
    bad[0][1] *= 1.001;
    let perturbed = atoms(v, bad, abc_hess(aa, bb, cc, x, y, z));
    let diff = (perturbed.kappa - exact.kappa).abs();
    println!("perturbed-jet kappa shift: {diff:.3e}");
    assert!(
        diff > 1e-10,
        "the pointwise check has no teeth: a 1e-3 perturbation moved kappa by only {diff:.3e}"
    );
}

#[test]
fn beltrami_twist_equals_lambda() {
    // For curl om = lambda om the twist is exactly lambda: with xi = om/rho,
    //   xi . curl xi = (lambda/rho) xi . om - rho^{-2} xi . (Grad rho x om) = lambda,
    // the second term vanishing because Grad rho x om is orthogonal to om.
    // ABC has curl u = u and om = u, hence lambda = 1.
    let n = 48;
    let grid = GridSpec::cubic(n, 2.0 * PI);
    let ops = SpectralOps::<f64>::new(&grid);
    let om = build(&grid, |x, y, z| abc_u(1.0, 0.7, 0.5, x, y, z));
    let om_hat = to_spectral(&om, &grid);
    let field = atoms_field(&om_hat, &ops, &grid);
    let rho_max = field.iter().fold(0.0_f64, |m, a| m.max(a.rho));
    let mut worst = 0.0_f64;
    let mut count = 0usize;
    for a in field.iter() {
        if a.rho > 0.2 * rho_max {
            worst = worst.max((a.tw - 1.0).abs());
            count += 1;
        }
    }
    println!("Beltrami twist: worst |tw - 1| = {worst:.3e} over {count} points");
    assert!(count > 1000);
    assert!(worst < 1e-11, "tw deviates from lambda = 1 by {worst:.3e}");

    // COUNTER-TEST: a NON-Beltrami field must fail the same assertion. Scale the
    // third component, which breaks curl om = om while keeping div om = 0.
    let om2 = build(&grid, |x, y, z| {
        let u = abc_u(1.0, 0.7, 0.5, x, y, z);
        [u[0], u[1], 0.3 * u[2]]
    });
    let hat2 = to_spectral(&om2, &grid);
    let f2 = atoms_field(&hat2, &ops, &grid);
    let rho_max2 = f2.iter().fold(0.0_f64, |m, a| m.max(a.rho));
    let worst2 = f2
        .iter()
        .filter(|a| a.rho > 0.2 * rho_max2)
        .fold(0.0_f64, |m, a| m.max((a.tw - 1.0).abs()));
    println!("non-Beltrami control: worst |tw - 1| = {worst2:.3e}");
    assert!(
        worst2 > 1e-2,
        "the twist check has no teeth: a non-Beltrami field still gave {worst2:.3e}"
    );
}

// =============================================================================
// 2.  straight and bent vortex tubes
// =============================================================================

#[test]
fn straight_tube_has_zero_curvature() {
    // om = (0, 0, 2 + sin x sin y) is divergence-free and nowhere zero, so
    // xi = (0, 0, 1) identically and B = Grad xi vanishes: kappa, theta and tw are
    // all exactly zero and the near-inflection fraction must report 1. The field
    // has nonzero mean, so it is not a curl on T^3; that is irrelevant to a
    // kinematic check on the geometry of the direction field, and it is fed to the
    // raw-vorticity entry point, which never reconstructs a velocity.
    let n = 32;
    let grid = GridSpec::cubic(n, 2.0 * PI);
    let ops = SpectralOps::<f64>::new(&grid);
    let om = build(&grid, |x, y, _z| [0.0, 0.0, 2.0 + x.sin() * y.sin()]);
    let om_hat = to_spectral(&om, &grid);
    let (f, fr) = functionals_and_fractions(&om_hat, &ops, &grid);
    println!(
        "straight tube: K = {:.3e}, flux_len = {:.6}, infl_frac_floor = {:.6}, infl_frac_res = {:.6}",
        f.k, fr.flux_len, fr.infl_frac_floor, fr.infl_frac_res
    );
    let k_nyq = PI / grid.dx();
    assert!(
        f.k.abs() / (fr.flux_len * k_nyq) < 1e-12,
        "K should vanish, got {:.3e}",
        f.k
    );
    assert!(
        fr.infl_frac_floor > 0.999_999,
        "near-inflection fraction should be 1, got {}",
        fr.infl_frac_floor
    );
    assert!(f.th.abs() / fr.flux_len < 1e-12);
    assert!(f.tw.abs() / fr.flux_len < 1e-12);
}

#[test]
fn bent_tube_curvature_matches_the_computed_value() {
    // COUNTER-TEST to the straight tube. om = (delta cos z, 0, 1) is
    // divergence-free and its integral curves are (delta sin z, y0, z) to leading
    // order, whose curvature is delta |sin z| / (1 + delta^2 cos^2 z)^{3/2}, peaking
    // at exactly delta. Both straight-tube assertions must fail here.
    let n = 32;
    let grid = GridSpec::cubic(n, 2.0 * PI);
    let ops = SpectralOps::<f64>::new(&grid);
    let delta = 1e-3;
    let om = build(&grid, |_x, _y, z| [delta * z.cos(), 0.0, 1.0]);
    let om_hat = to_spectral(&om, &grid);
    let field = atoms_field(&om_hat, &ops, &grid);
    let kmax = field.iter().fold(0.0_f64, |m, a| m.max(a.kappa));
    let rel = (kmax - delta).abs() / delta;
    println!("bent tube: max kappa = {kmax:.6e}, expected {delta:.6e}, relative {rel:.3e}");
    assert!(
        rel < 1e-5,
        "max kappa {kmax:.6e} against expected {delta:.6e}"
    );

    let (f, fr) = functionals_and_fractions(&om_hat, &ops, &grid);
    println!(
        "bent tube: K = {:.6e}, infl_frac_floor = {:.6}, infl_frac_res = {:.6}",
        f.k, fr.infl_frac_floor, fr.infl_frac_res
    );
    assert!(
        fr.infl_frac_floor < 0.1,
        "the straight-tube inflection assertion must fail here, got {}",
        fr.infl_frac_floor
    );
    let k_nyq = PI / grid.dx();
    assert!(
        f.k.abs() / (fr.flux_len * k_nyq) > 1e-12,
        "the straight-tube K assertion must fail here"
    );
}

// =============================================================================
// 3.  vortex ring
// =============================================================================

/// Axisymmetric vortex ring `om = f(s) e_phi`, `s` the distance from the core
/// circle of radius `rr` in the plane `z = z0`, `f` a Gaussian of width `a`.
/// Divergence-free exactly, since `div(f e_phi) = r^{-1} d_phi f = 0`.
fn ring_omega(grid: &GridSpec, rr: f64, a: f64) -> [Array3<f64>; 3] {
    let c = PI;
    build(grid, |x, y, z| {
        let (dx, dy, dz) = (x - c, y - c, z - c);
        let r = (dx * dx + dy * dy).sqrt();
        if r < 1e-12 {
            return [0.0, 0.0, 0.0];
        }
        let s2 = (r - rr) * (r - rr) + dz * dz;
        let f = (-s2 / (2.0 * a * a)).exp();
        [-f * dy / r, f * dx / r, 0.0]
    })
}

#[test]
fn vortex_ring_curvature_is_one_over_the_cylindrical_radius() {
    // For om = f(s) e_phi the direction is xi = e_phi everywhere on the support and
    // (e_phi . Grad) e_phi = -e_r / r, so kappa = 1/r EXACTLY, independently of f.
    // On the core circle r = rr this is the stated 1/rr. theta = div e_phi = 0 and
    // tw = e_phi . curl e_phi = 0, since curl e_phi = e_z/r.
    let n = 96;
    let grid = GridSpec::cubic(n, 2.0 * PI);
    let ops = SpectralOps::<f64>::new(&grid);
    let (rr, a) = (1.0, 0.3);
    let om_hat = to_spectral(&ring_omega(&grid, rr, a), &grid);
    let field = atoms_field(&om_hat, &ops, &grid);

    let rho_max = field.iter().fold(0.0_f64, |m, at| m.max(at.rho));
    let mut worst = 0.0_f64;
    let mut worst_core = 0.0_f64;
    let mut count = 0usize;
    let mut core_count = 0usize;
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                let at = field[(i * n + j) * n + k];
                if at.rho < 0.05 * rho_max {
                    continue;
                }
                let (x, y, _z) = coords(&grid, i, j, k);
                let r = ((x - PI).powi(2) + (y - PI).powi(2)).sqrt();
                let rel = (at.kappa - 1.0 / r).abs() * r;
                worst = worst.max(rel);
                count += 1;
                if (r - rr).abs() < 0.5 * grid.dx() {
                    worst_core = worst_core.max((at.kappa - 1.0 / rr).abs());
                    core_count += 1;
                }
            }
        }
    }
    // On the core band |r - rr| < dx/2 the sharp statement is still kappa = 1/r; the
    // residual against the CONSTANT 1/rr is the band width itself, (dx/2)/rr^2, and
    // the assertion is written against that bound rather than against zero.
    let band = 0.5 * grid.dx() / (rr * rr);
    println!(
        "ring: worst relative |kappa - 1/r| = {worst:.3e} over {count} points; \
on the core band worst |kappa - 1/rr| = {worst_core:.3e} over {core_count} points, \
band-width bound {band:.3e}"
    );
    assert!(count > 5000 && core_count > 20);
    assert!(worst < 2e-3, "kappa vs 1/r: {worst:.3e}");
    assert!(
        worst_core < 1.1 * band,
        "core kappa vs 1/rr: {worst_core:.3e} exceeds the band-width bound {band:.3e}"
    );

    // COUNTER-TEST: comparing kappa against the CONSTANT 1/rr away from the core
    // must fail, so the pointwise check is testing 1/r and not a constant.
    let mut worst_const = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                let at = field[(i * n + j) * n + k];
                if at.rho < 0.05 * rho_max {
                    continue;
                }
                let (x, y, _z) = coords(&grid, i, j, k);
                let r = ((x - PI).powi(2) + (y - PI).powi(2)).sqrt();
                if (r - rr).abs() > 2.0 * grid.dx() {
                    worst_const = worst_const.max((at.kappa - 1.0 / rr).abs() * r);
                }
            }
        }
    }
    println!("ring counter-test: worst relative |kappa - 1/rr| off the core = {worst_const:.3e}");
    assert!(
        worst_const > 1e-2,
        "the 1/r check has no teeth: a constant 1/rr also passed at {worst_const:.3e}"
    );
}

#[test]
fn vortex_ring_total_curvature_matches_the_closed_form() {
    // K = Int rho kappa dV = Int f(s) r^{-1} dV, and dV = r dr dz dphi, so
    //   K = 2 pi Int f(s) dr dz = 2 pi (2 pi a^2) = 4 pi^2 a^2,
    // independently of the ring radius. Likewise
    //   L32 = Int f^{3/2} 2 pi r dr dz = 4 pi^2 rr a^2 / 1.5,
    // the r-weight integrating to rr because a Gaussian is even about the core.
    let n = 96;
    let grid = GridSpec::cubic(n, 2.0 * PI);
    let ops = SpectralOps::<f64>::new(&grid);
    let (rr, a) = (1.0, 0.3);
    let om_hat = to_spectral(&ring_omega(&grid, rr, a), &grid);
    let f = functionals(&om_hat, &ops, &grid);
    let k_exact = 4.0 * PI * PI * a * a;
    let l32_exact = 4.0 * PI * PI * rr * a * a / 1.5;
    let rel_k = (f.k - k_exact).abs() / k_exact;
    let rel_l = (f.l32 - l32_exact).abs() / l32_exact;
    println!(
        "ring: K = {:.6} against {:.6} (rel {:.3e}); L32 = {:.6} against {:.6} (rel {:.3e}); R = {:.6}",
        f.k, k_exact, rel_k, f.l32, l32_exact, rel_l, f.r
    );
    assert!(rel_k < 0.01, "K relative error {rel_k:.3e}");
    assert!(rel_l < 0.02, "L32 relative error {rel_l:.3e}");

    // COUNTER-TEST: the closed form has no dependence on the ring radius, so
    // doubling rr must leave K alone while moving L32 by the same factor.
    let om2 = to_spectral(&ring_omega(&grid, 1.6, a), &grid);
    let f2 = functionals(&om2, &ops, &grid);
    println!("ring at rr = 1.6: K = {:.6}, L32 = {:.6}", f2.k, f2.l32);
    assert!(
        (f2.k - k_exact).abs() / k_exact < 0.02,
        "K must not move with rr, got {:.6}",
        f2.k
    );
    assert!(
        (f2.l32 / f.l32 - 1.6).abs() < 0.05,
        "L32 must scale with rr, got ratio {:.4}",
        f2.l32 / f.l32
    );
}

// =============================================================================
// 4.  div om = 0, the sharpest single check on the jet pipeline
// =============================================================================

/// A random band-limited divergence-free field, from an explicit mode list.
/// `lambda` realises `u -> lambda u(lambda x)` at integer `lambda`, which preserves
/// the period on `T^3`.
fn random_solenoidal(grid: &GridSpec, seed: u64, lambda: f64) -> [Array3<f64>; 3] {
    let modes = mode_list(seed);
    build(grid, |x, y, z| {
        let mut u = [0.0; 3];
        for (k, a, b) in modes.iter() {
            let th = lambda * (k[0] * x + k[1] * y + k[2] * z);
            let (s, c) = (th.sin(), th.cos());
            for i in 0..3 {
                u[i] += lambda * (a[i] * c + b[i] * s);
            }
        }
        u
    })
}

/// Deterministic mode list, each amplitude projected transverse to its wavevector
/// so the field is divergence-free by construction.
fn mode_list(seed: u64) -> Vec<(Vec3, Vec3, Vec3)> {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as f64 / (1u64 << 31) as f64) - 1.0
    };
    let ks: [[f64; 3]; 5] = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 1.0],
        [1.0, -2.0, 0.0],
        [2.0, 1.0, -1.0],
        [0.0, 0.0, 3.0],
    ];
    ks.iter()
        .map(|k| {
            let kk = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
            let mut a = [next(), next(), next()];
            let mut b = [next(), next(), next()];
            let pa = (k[0] * a[0] + k[1] * a[1] + k[2] * a[2]) / kk;
            let pb = (k[0] * b[0] + k[1] * b[1] + k[2] * b[2]) / kk;
            for i in 0..3 {
                a[i] -= pa * k[i];
                b[i] -= pb * k[i];
            }
            (*k, a, b)
        })
        .collect()
}

#[test]
fn divergence_of_omega_forces_xi_dot_m_equal_minus_theta() {
    let n = 32;
    let grid = GridSpec::cubic(n, 2.0 * PI);
    let ops = SpectralOps::<f64>::new(&grid);
    let u_hat = to_spectral(&random_solenoidal(&grid, 7, 1.0), &grid);
    let d = curvature_diagnostics(&u_hat, &ops, &grid, 1.0e-3, 0.0, 0);
    println!(
        "random band-limited: div residual = {:.3e}, null_frac_floor = {:.3e}",
        d.div_residual, d.null_frac_floor
    );
    assert!(
        d.div_residual < 1e-11,
        "xi . m + theta residual {:.3e}",
        d.div_residual
    );

    // COUNTER-TEST: add a gradient to om, which breaks div om = 0 while leaving
    // every other part of the pipeline untouched. The same residual must blow up.
    let (snx, sny, snz) = grid.spectral_shape();
    let zero = Complex { re: 0.0, im: 0.0 };
    let mut om_hat: [Array3<Complex<f64>>; 3] =
        std::array::from_fn(|_| Array3::from_elem((snx, sny, snz), zero));
    ops.curl(&u_hat, &mut om_hat);
    // Grad of a single cosine mode: phi = cos(x + 2y), differentiated spectrally.
    let phi = build(&grid, |x, y, _z| [(x + 2.0 * y).cos(), 0.0, 0.0]);
    let phi_hat = to_spectral(&phi, &grid);
    for ix in 0..snx {
        for iy in 0..sny {
            for iz in 0..snz {
                let p = phi_hat[0][[ix, iy, iz]];
                let ks = [ops.kx[ix], ops.ky[iy], ops.kz[iz]];
                for (c, k) in ks.iter().enumerate() {
                    om_hat[c][[ix, iy, iz]].re += -k * p.im;
                    om_hat[c][[ix, iy, iz]].im += k * p.re;
                }
            }
        }
    }
    let jets = atoms_field(&om_hat, &ops, &grid);
    let rho_max = jets.iter().fold(0.0_f64, |m, a| m.max(a.rho));
    let (mut num, mut den) = (0.0, 0.0);
    for a in jets.iter() {
        if a.rho > 1e-12 * rho_max {
            let r = a.psi + a.theta;
            num += r * r;
            den += a.theta * a.theta;
        }
    }
    let bad = (num / den).sqrt();
    println!("counter-test with a gradient added to om: residual = {bad:.3e}");
    assert!(
        bad > 1e-2,
        "the div om = 0 check has no teeth: a non-solenoidal om gave {bad:.3e}"
    );
}

// =============================================================================
// 5.  scale invariances of R, and a counter-test on the exponent
// =============================================================================

#[test]
fn r_is_invariant_under_amplitude_rescaling_and_the_wrong_exponent_is_not() {
    // om -> c om leaves kappa untouched, so K -> c K and L32 -> c^{3/2} L32 and
    // R = K / L32^{2/3} is exactly invariant. The exponent 2/3 is the only one that
    // works: K / L32^{p} scales as c^{1 - 3p/2}.
    let n = 32;
    let grid = GridSpec::cubic(n, 2.0 * PI);
    let ops = SpectralOps::<f64>::new(&grid);
    let base = random_solenoidal(&grid, 11, 1.0);
    let c = 8.0;
    let scaled: [Array3<f64>; 3] = std::array::from_fn(|i| base[i].mapv(|v| c * v));
    let (snx, sny, snz) = grid.spectral_shape();
    let zero = Complex { re: 0.0, im: 0.0 };
    let mut om1: [Array3<Complex<f64>>; 3] =
        std::array::from_fn(|_| Array3::from_elem((snx, sny, snz), zero));
    let mut om2: [Array3<Complex<f64>>; 3] =
        std::array::from_fn(|_| Array3::from_elem((snx, sny, snz), zero));
    ops.curl(&to_spectral(&base, &grid), &mut om1);
    ops.curl(&to_spectral(&scaled, &grid), &mut om2);
    let f1 = functionals(&om1, &ops, &grid);
    let f2 = functionals(&om2, &ops, &grid);

    let rel_k = (f2.k / f1.k - c).abs() / c;
    let rel_l = (f2.l32 / f1.l32 - c.powf(1.5)).abs() / c.powf(1.5);
    let rel_r = (f2.r / f1.r - 1.0).abs();
    println!(
        "amplitude c = {c}: K ratio {:.12} (expect {c}), L32 ratio {:.12} (expect {:.6}), R ratio {:.12}",
        f2.k / f1.k,
        f2.l32 / f1.l32,
        c.powf(1.5),
        f2.r / f1.r
    );
    assert!(rel_k < 1e-12 && rel_l < 1e-12);
    assert!(rel_r < 1e-12, "R moved by {rel_r:.3e} under om -> c om");

    // COUNTER-TEST: the wrong exponent 0.6 must FAIL, moving by c^{1 - 0.9} = c^{0.1}.
    let wrong1 = f1.k / f1.l32.powf(0.6);
    let wrong2 = f2.k / f2.l32.powf(0.6);
    let predicted = c.powf(0.1);
    let got = wrong2 / wrong1;
    println!("exponent 0.6: ratio {got:.6}, predicted {predicted:.6}");
    assert!(
        (got - 1.0).abs() > 0.1,
        "the invariance test has no teeth: exponent 0.6 also gave ratio {got:.6}"
    );
    assert!((got / predicted - 1.0).abs() < 1e-10);
}

#[test]
fn k_and_l32_have_length_dimension_zero() {
    // Under u -> lambda u(lambda x) at integer lambda, K and L32 are each invariant
    // on R^3, so on T^3, where the map tiles lambda^3 copies of the structure into
    // the same box, each picks up EXACTLY lambda^3. R = K / L32^{2/3} therefore picks
    // up lambda on T^3 rather than being invariant there, and that is the derived
    // prediction the same run checks.
    let n = 64;
    let grid = GridSpec::cubic(n, 2.0 * PI);
    let ops = SpectralOps::<f64>::new(&grid);
    let lambda = 2.0;
    let (snx, sny, snz) = grid.spectral_shape();
    let zero = Complex { re: 0.0, im: 0.0 };
    let mut om1: [Array3<Complex<f64>>; 3] =
        std::array::from_fn(|_| Array3::from_elem((snx, sny, snz), zero));
    let mut om2: [Array3<Complex<f64>>; 3] =
        std::array::from_fn(|_| Array3::from_elem((snx, sny, snz), zero));
    ops.curl(
        &to_spectral(&random_solenoidal(&grid, 3, 1.0), &grid),
        &mut om1,
    );
    ops.curl(
        &to_spectral(&random_solenoidal(&grid, 3, lambda), &grid),
        &mut om2,
    );
    let f1 = functionals(&om1, &ops, &grid);
    let f2 = functionals(&om2, &ops, &grid);
    let l3 = lambda.powi(3);
    let rk = f2.k / f1.k;
    let rl = f2.l32 / f1.l32;
    let rr = f2.r / f1.r;
    println!(
        "lambda = {lambda}: K ratio {rk:.10} (expect {l3}), L32 ratio {rl:.10} (expect {l3}), \
R ratio {rr:.10} (expect {lambda})"
    );
    // The tolerance is set by the GRID QUADRATURE, not by the identity. rho^{3/2}
    // is band-limited and its ratio lands within 5e-8; rho kappa is not, since kappa
    // holds a division, so the trapezoidal sum is only spectrally accurate and the
    // lambda = 2 field, whose structures are half the size, is sampled less finely.
    // The residual falls with n and is reported rather than absorbed.
    assert!((rl / l3 - 1.0).abs() < 1e-6, "L32 ratio {rl}");
    assert!((rk / l3 - 1.0).abs() < 1e-4, "K ratio {rk}");
    assert!((rr / lambda - 1.0).abs() < 1e-4, "R ratio {rr}");

    // COUNTER-TEST: the alternative reading, that R is invariant on T^3, is
    // rejected by the same numbers.
    assert!(
        (rr - 1.0).abs() > 0.5,
        "R came out invariant on T^3, which contradicts the tiling count"
    );
}

// =============================================================================
// 6.  the flux measure rho dV = dPhi ds
// =============================================================================

/// `om` and `Grad om` of the analytic mode-sum field, evaluated at an arbitrary
/// point. No grid, no transform: the field is a trigonometric polynomial and this
/// is its exact value, so the marching below has no interpolation error.
fn analytic_omega(modes: &[(Vec3, Vec3, Vec3)], x: Vec3) -> Vec3 {
    let mut v = [0.0; 3];
    for (k, a, b) in modes.iter() {
        let th = k[0] * x[0] + k[1] * x[1] + k[2] * x[2];
        let (s, c) = (th.sin(), th.cos());
        // om = curl u with u = A cos(k.x) + B sin(k.x): om = -k x A sin + k x B cos.
        let ka = [
            k[1] * a[2] - k[2] * a[1],
            k[2] * a[0] - k[0] * a[2],
            k[0] * a[1] - k[1] * a[0],
        ];
        let kb = [
            k[1] * b[2] - k[2] * b[1],
            k[2] * b[0] - k[0] * b[2],
            k[0] * b[1] - k[1] * b[0],
        ];
        for i in 0..3 {
            v[i] += -ka[i] * s + kb[i] * c;
        }
    }
    v
}

#[test]
fn the_flux_measure_is_transported_along_the_vortex_lines() {
    // Transport a small transversal disc along the integral curves of xi and check
    // that |om| times the disc area is constant. That is div om = 0 written in the
    // tube's own variables, and it is what makes |om| dV = dPhi ds, hence what makes
    // K the flux average of the total curvature of the vortex lines. Ports section 7
    // of ~/leray/scripts/29_integral_functionals.jl.
    let modes = mode_list(23);
    let xi_at = |z: Vec3| -> Vec3 {
        let v = analytic_omega(&modes, z);
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / n, v[1] / n, v[2] / n]
    };
    let march = |mut z: Vec3, len: f64, steps: usize| -> Vec3 {
        if steps == 0 {
            return z;
        }
        let h = len / steps as f64;
        for _ in 0..steps {
            let k1 = xi_at(z);
            let k2 = xi_at(std::array::from_fn(|i| z[i] + 0.5 * h * k1[i]));
            let k3 = xi_at(std::array::from_fn(|i| z[i] + 0.5 * h * k2[i]));
            let k4 = xi_at(std::array::from_fn(|i| z[i] + h * k3[i]));
            z = std::array::from_fn(|i| {
                z[i] + h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
            });
        }
        z
    };

    // A start point well away from a null.
    let mut x0 = [0.7, 1.9, 4.1];
    for t in 0..40 {
        let v = analytic_omega(&modes, x0);
        if (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() > 1.0 {
            break;
        }
        x0 = [0.7 + 0.31 * t as f64, 1.9 + 0.17 * t as f64, 4.1];
    }
    let xi0 = xi_at(x0);
    // An orthonormal transversal frame at the start point.
    let seed = if xi0[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let mut e1 = [
        xi0[1] * seed[2] - xi0[2] * seed[1],
        xi0[2] * seed[0] - xi0[0] * seed[2],
        xi0[0] * seed[1] - xi0[1] * seed[0],
    ];
    let ne = (e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]).sqrt();
    for v in e1.iter_mut() {
        *v /= ne;
    }
    let e2 = [
        xi0[1] * e1[2] - xi0[2] * e1[1],
        xi0[2] * e1[0] - xi0[0] * e1[2],
        xi0[0] * e1[1] - xi0[1] * e1[0],
    ];

    let del = 1e-3;
    let nring = 8;
    let flux_at = |len: f64| -> f64 {
        let steps = ((len * 400.0).round() as usize).max(1);
        let cen = march(x0, len, steps);
        let ring: Vec<Vec3> = (0..nring)
            .map(|q| {
                let t = 2.0 * PI * q as f64 / nring as f64;
                let start: Vec3 =
                    std::array::from_fn(|i| x0[i] + del * (t.cos() * e1[i] + t.sin() * e2[i]));
                march(start, len, steps)
            })
            .collect();
        let vc = analytic_omega(&modes, cen);
        let rho = (vc[0] * vc[0] + vc[1] * vc[1] + vc[2] * vc[2]).sqrt();
        let xc: Vec3 = [vc[0] / rho, vc[1] / rho, vc[2] / rho];
        // Project the transported ring onto the plane normal to xi and take its area
        // by the shoelace formula.
        let d0: Vec3 = std::array::from_fn(|i| ring[0][i] - cen[i]);
        let mut f1 = [
            xc[1] * d0[2] - xc[2] * d0[1],
            xc[2] * d0[0] - xc[0] * d0[2],
            xc[0] * d0[1] - xc[1] * d0[0],
        ];
        let nf = (f1[0] * f1[0] + f1[1] * f1[1] + f1[2] * f1[2]).sqrt();
        for v in f1.iter_mut() {
            *v /= nf;
        }
        let f2 = [
            xc[1] * f1[2] - xc[2] * f1[1],
            xc[2] * f1[0] - xc[0] * f1[2],
            xc[0] * f1[1] - xc[1] * f1[0],
        ];
        let pts: Vec<(f64, f64)> = ring
            .iter()
            .map(|r| {
                let d: Vec3 = std::array::from_fn(|i| r[i] - cen[i]);
                (
                    d[0] * f1[0] + d[1] * f1[1] + d[2] * f1[2],
                    d[0] * f2[0] + d[1] * f2[1] + d[2] * f2[2],
                )
            })
            .collect();
        let mut area = 0.0;
        for q in 0..nring {
            let (a, b) = pts[q];
            let (c, d) = pts[(q + 1) % nring];
            area += a * d - c * b;
        }
        rho * 0.5 * area.abs()
    };

    let f0 = flux_at(0.0);
    println!("flux at s = 0: {f0:.9e}");
    let mut worst = 0.0_f64;
    for len in [0.25_f64, 0.5, 1.0] {
        let f = flux_at(len);
        let rel = (f / f0 - 1.0).abs();
        println!("  arclength {len:.2}: flux ratio {:.9}", f / f0);
        worst = worst.max(rel);
    }
    assert!(
        worst < 5e-3,
        "the flux is not transported: worst relative drift {worst:.3e}"
    );

    // COUNTER-TEST: marching along a direction that is NOT the vortex direction must
    // break the transport. Rotate xi by 30 degrees towards e1 at every step.
    let xi_wrong = |z: Vec3| -> Vec3 {
        let t = xi_at(z);
        let m: Vec3 = std::array::from_fn(|i| 0.866 * t[i] + 0.5 * e1[i]);
        let n = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt();
        std::array::from_fn(|i| m[i] / n)
    };
    let march_wrong = |mut z: Vec3, len: f64, steps: usize| -> Vec3 {
        let h = len / steps as f64;
        for _ in 0..steps {
            let k1 = xi_wrong(z);
            z = std::array::from_fn(|i| z[i] + h * k1[i]);
        }
        z
    };
    let len = 1.0;
    let steps = 400;
    let cen = march_wrong(x0, len, steps);
    let ring: Vec<Vec3> = (0..nring)
        .map(|q| {
            let t = 2.0 * PI * q as f64 / nring as f64;
            let start: Vec3 =
                std::array::from_fn(|i| x0[i] + del * (t.cos() * e1[i] + t.sin() * e2[i]));
            march_wrong(start, len, steps)
        })
        .collect();
    let vc = analytic_omega(&modes, cen);
    let rho = (vc[0] * vc[0] + vc[1] * vc[1] + vc[2] * vc[2]).sqrt();
    let mut area = 0.0;
    for q in 0..nring {
        let a: Vec3 = std::array::from_fn(|i| ring[q][i] - cen[i]);
        let b: Vec3 = std::array::from_fn(|i| ring[(q + 1) % nring][i] - cen[i]);
        let cr = [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ];
        area += 0.5 * (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
    }
    let wrong = rho * area;
    println!(
        "counter-test, marching 30 degrees off the vortex direction: flux ratio {:.6}",
        wrong / f0
    );
    assert!(
        (wrong / f0 - 1.0).abs() > 1e-2,
        "the flux check has no teeth: an off-direction march also gave {:.6}",
        wrong / f0
    );
}

// =============================================================================
// 7.  resolution cost of the third derivative
// =============================================================================

#[test]
fn k_and_l32_converge_under_refinement_while_the_second_order_atoms_do_not() {
    // `tau` and `chi` need the second derivative of `xi`, hence the third of `u`,
    // and a third derivative weights the spectrum by `|k|^6` against `|k|^2` for a
    // first. On a band-limited field that costs nothing, and the obstruction is not
    // the resolution: both divide by `kappa^2` with `|c| = kappa`, so both diverge
    // like `1/kappa` at an inflection point of the vortex line, and refining the
    // grid only finds points with smaller `kappa`. `K` and `L32`, whose integrands
    // stay bounded, converge.
    let modes_field = |n: usize| {
        let grid = GridSpec::cubic(n, 2.0 * PI);
        let ops = SpectralOps::<f64>::new(&grid);
        let (snx, sny, snz) = grid.spectral_shape();
        let zero = Complex { re: 0.0, im: 0.0 };
        let mut om: [Array3<Complex<f64>>; 3] =
            std::array::from_fn(|_| Array3::from_elem((snx, sny, snz), zero));
        ops.curl(
            &to_spectral(&random_solenoidal(&grid, 17, 1.0), &grid),
            &mut om,
        );
        let (f, fr) = functionals_and_fractions(&om, &ops, &grid);
        (f, fr)
    };
    let ns = [24usize, 32, 48, 64];
    let mut ks = Vec::new();
    let mut ls = Vec::new();
    let mut tas = Vec::new();
    let mut chs = Vec::new();
    for n in ns {
        let (f, fr) = modes_field(n);
        println!(
            "  n={n:>3}: K {:.9e}  L32 {:.9e}  R {:.6}  Ta {:+.4e}  Ch {:+.4e}  \
infl_frac_res {:.3e}",
            f.k, f.l32, f.r, f.ta, f.ch, fr.infl_frac_res
        );
        ks.push(f.k);
        ls.push(f.l32);
        tas.push(f.ta);
        chs.push(f.ch);
    }
    let rel = |v: &[f64], i: usize| (v[i] - v[i - 1]).abs() / v[i].abs().max(1e-300);
    for i in 1..ns.len() {
        println!(
            "  n={} against n={}: K {:.3e}  L32 {:.3e}  Ta {:.3e}  Ch {:.3e}",
            ns[i],
            ns[i - 1],
            rel(&ks, i),
            rel(&ls, i),
            rel(&tas, i),
            rel(&chs, i)
        );
    }
    let last = ns.len() - 1;
    assert!(
        rel(&ks, last) < 1e-3,
        "K has not converged: {:.3e}",
        rel(&ks, last)
    );
    assert!(
        rel(&ls, last) < 1e-5,
        "L32 has not converged: {:.3e}",
        rel(&ls, last)
    );
    // COUNTER-TEST: the same refinement must NOT settle the second-order atoms.
    // `Ch` comes out near zero on this field, so its relative differences say
    // nothing; `Ta` is the one the statement rests on.
    assert!(
        rel(&tas, last) > 1e-2,
        "the second-order atoms came out convergent, which contradicts the 1/kappa divergence"
    );
}
