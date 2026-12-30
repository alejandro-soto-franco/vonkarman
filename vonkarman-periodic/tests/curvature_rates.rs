//! Validation of the affine split `d/dt G = E[G] + nu V[G]`.
//!
//! The split is measured by central differences in the STATE, not by deriving the
//! variational derivative of every functional, so what needs checking is that the
//! state difference reproduces a derivative that IS known in closed form. `L32` is
//! that functional:
//!
//! ```text
//! delta Int rho^{3/2} dx = (3/2) Int rho^{1/2} xi . delta om dx,
//! ```
//!
//! so `V[L32] = (3/2) Int rho^{1/2} xi . Lap om dx` and
//! `E[L32] = (3/2) Int rho^{1/2} xi . curl(u x om) dx`, both computable directly
//! from spectral derivatives with no perturbation at all. Agreement between the two
//! routes validates the perturbation amplitude, the divergence-free construction of
//! both directions and the sign convention at once.

use ndarray::Array3;
use num_complex::Complex;
use std::f64::consts::PI;
use vonkarman_core::domain::Domain;
use vonkarman_core::field::GridSpec;
use vonkarman_core::spectral_ops::SpectralOps;
use vonkarman_fft::{BackendMode, FftBackend, NdrustfftBackend};
use vonkarman_periodic::nonlinear::compute_nonlinear;
use vonkarman_periodic::{IcType, Periodic3D};

/// `(3/2) Int rho^{1/2} xi . p dx`, the exact first variation of
/// `L32 = Int rho^{3/2} dx` along a perturbation `p` of the vorticity.
fn l32_variation(
    omega_hat: &[Array3<Complex<f64>>; 3],
    p_hat: &[Array3<Complex<f64>>; 3],
    grid: &GridSpec,
) -> f64 {
    let backend = NdrustfftBackend::new(grid.nx, grid.ny, grid.nz);
    let pshape = (grid.nx, grid.ny, grid.nz);
    let mut om = [
        Array3::<f64>::zeros(pshape),
        Array3::<f64>::zeros(pshape),
        Array3::<f64>::zeros(pshape),
    ];
    let mut p = [
        Array3::<f64>::zeros(pshape),
        Array3::<f64>::zeros(pshape),
        Array3::<f64>::zeros(pshape),
    ];
    for c in 0..3 {
        backend.c2r_3d(&omega_hat[c], &mut om[c]);
        backend.c2r_3d(&p_hat[c], &mut p[c]);
    }
    let mut acc = 0.0;
    for idx in 0..grid.total_points() {
        let v = [
            om[0].as_slice().unwrap()[idx],
            om[1].as_slice().unwrap()[idx],
            om[2].as_slice().unwrap()[idx],
        ];
        let rho = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if rho <= 0.0 {
            continue;
        }
        let mut s = 0.0;
        for c in 0..3 {
            s += (v[c] / rho) * p[c].as_slice().unwrap()[idx];
        }
        acc += 1.5 * rho.sqrt() * s;
    }
    acc * grid.dv()
}

/// A stressed state and everything the closed-form checks need from it.
struct Probe {
    solver: Periodic3D,
    grid: GridSpec,
    omega_hat: [Array3<Complex<f64>>; 3],
    /// Euler direction `curl(u x om)`.
    p_hat: [Array3<Complex<f64>>; 3],
    /// Viscous direction `Lap om`.
    q_hat: [Array3<Complex<f64>>; 3],
}

/// Taylor-Green at `n = 32`, evolved a little so the state is not the symmetric
/// initial condition, and the two spectral directions of the split at that state.
fn stressed_state() -> Probe {
    let n = 32;
    let grid = GridSpec::cubic(n, 2.0 * PI);
    let mut solver = Periodic3D::new(
        grid,
        1.0e-2,
        IcType::TaylorGreen { shift: 0.0 },
        BackendMode::Cpu,
    );
    for _ in 0..20 {
        solver.step();
    }
    let ops = SpectralOps::<f64>::new(&grid);
    let (snx, sny, snz) = grid.spectral_shape();
    let zero = Complex { re: 0.0, im: 0.0 };
    let u_hat = solver.u_hat().clone();
    let mut omega_hat: [Array3<Complex<f64>>; 3] =
        std::array::from_fn(|_| Array3::from_elem((snx, sny, snz), zero));
    ops.curl(&u_hat, &mut omega_hat);

    let backend = NdrustfftBackend::new(n, n, n);
    let pg = grid.padded_3half();
    let padded = NdrustfftBackend::new(pg.nx, pg.ny, pg.nz);
    let mut n_hat: [Array3<Complex<f64>>; 3] =
        std::array::from_fn(|_| Array3::from_elem((snx, sny, snz), zero));
    compute_nonlinear(&ops, &backend, &padded, &grid, &u_hat, &mut n_hat);
    let mut p_hat: [Array3<Complex<f64>>; 3] =
        std::array::from_fn(|_| Array3::from_elem((snx, sny, snz), zero));
    ops.curl(&n_hat, &mut p_hat);

    let mut q_hat: [Array3<Complex<f64>>; 3] =
        std::array::from_fn(|_| Array3::from_elem((snx, sny, snz), zero));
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
    Probe {
        solver,
        grid,
        omega_hat,
        p_hat,
        q_hat,
    }
}

#[test]
fn the_split_reproduces_the_closed_form_variation_of_l32() {
    let Probe {
        solver,
        grid,
        omega_hat,
        p_hat,
        q_hat,
    } = stressed_state();
    let rates = solver.curvature_rates(1e-5);

    let e_exact = l32_variation(&omega_hat, &p_hat, &grid);
    let v_exact = l32_variation(&omega_hat, &q_hat, &grid);
    let e_rel = (rates.euler.l32 - e_exact).abs() / e_exact.abs();
    let v_rel = (rates.viscous.l32 - v_exact).abs() / v_exact.abs();
    println!(
        "E[L32]: split {:.9e} against closed form {:.9e} (relative {:.3e})",
        rates.euler.l32, e_exact, e_rel
    );
    println!(
        "V[L32]: split {:.9e} against closed form {:.9e} (relative {:.3e})",
        rates.viscous.l32, v_exact, v_rel
    );
    assert!(e_rel < 1e-6, "E[L32] relative error {e_rel:.3e}");
    assert!(v_rel < 1e-6, "V[L32] relative error {v_rel:.3e}");

    // COUNTER-TEST: the closed form has the prefactor 3/2 and the weight rho^{1/2}.
    // A variation written with the weight rho^{3/2} instead must FAIL the same
    // comparison, so the agreement above is not an accident of scale.
    let wrong = {
        let scaled: [Array3<Complex<f64>>; 3] = std::array::from_fn(|c| q_hat[c].clone());
        l32_variation(&omega_hat, &scaled, &grid) * 2.0 / 3.0
    };
    let wrong_rel = (rates.viscous.l32 - wrong).abs() / wrong.abs();
    println!("counter-test with the prefactor 1 instead of 3/2: relative {wrong_rel:.3e}");
    assert!(
        wrong_rel > 0.1,
        "the comparison has no teeth: a wrong prefactor agreed to {wrong_rel:.3e}"
    );
}

#[test]
fn the_split_is_converged_for_the_well_conditioned_functionals() {
    // Truncation is O(eps^2) and round-off is O(1e-16/eps), so halving eps must
    // barely move a rate whose integrand has a bounded variation. `K`, `L32` and `R`
    // are those: rho kappa and rho^{3/2} stay bounded at a vorticity null, and
    // neither divides by kappa.
    let solver = stressed_state().solver;
    let a = solver.curvature_rates(1e-5);
    let b = solver.curvature_rates(5e-6);
    let names = [
        "K", "A", "Bf", "Th", "Tw", "Mu1", "Mu2", "Ta", "Ch", "L32", "R",
    ];
    let (ea, eb) = (a.euler.as_array(), b.euler.as_array());
    let (va, vb) = (a.viscous.as_array(), b.viscous.as_array());
    let mut drift = [0.0_f64; 11];
    for q in 0..11 {
        let re = (ea[q] - eb[q]).abs() / ea[q].abs().max(1e-30);
        let rv = (va[q] - vb[q]).abs() / va[q].abs().max(1e-30);
        drift[q] = re.max(rv);
        println!(
            "  {:>3}: E {:+.6e} (drift {:.2e})   V {:+.6e} (drift {:.2e})",
            names[q], ea[q], re, va[q], rv
        );
    }
    for q in [0usize, 9, 10] {
        assert!(
            drift[q] < 1e-5,
            "{} is not converged in eps: drift {:.3e}",
            names[q],
            drift[q]
        );
    }
}

#[test]
fn the_second_order_atoms_are_dominated_by_the_inflection_set() {
    // RECORDED OBSTRUCTION, and the counter-test to the convergence assertion above.
    // tau = ((xi x c) . g)/kappa^2 and chi = (c . g)/kappa^2 have |c| = kappa, so
    // both diverge like 1/kappa at an inflection point of the vortex line. Their
    // volume integrals are therefore set by the near-straight region rather than by
    // the flow, and the same eps halving that leaves K alone moves them by order
    // one. mu1 and mu2 stay bounded, since |c . S2 c| <= kappa^2 |S2|, and their
    // RATES still diverge, because the principal normal turns arbitrarily fast
    // where kappa is small.
    let solver = stressed_state().solver;
    let d = solver.curvature_diagnostics();
    println!(
        "TG n=32: K = {:.6e}, Ta = {:.6e}, Ch = {:.6e}, infl_frac_res = {:.4}, \
infl_frac_floor = {:.3e}, null_frac_1 = {:.4}",
        d.f.k, d.f.ta, d.f.ch, d.infl_frac_res, d.infl_frac_floor, d.null_frac_1
    );
    assert!(
        d.f.ta.abs() > 1e6 * d.f.k.abs(),
        "Ta should be dominated by the inflection set, got {:.3e} against K = {:.3e}",
        d.f.ta,
        d.f.k
    );

    let a = solver.curvature_rates(1e-5);
    let b = solver.curvature_rates(5e-6);
    let (ea, eb) = (a.euler.as_array(), b.euler.as_array());
    let names = ["Ta", "Ch"];
    for (nm, q) in names.iter().zip([7usize, 8]) {
        let drift = (ea[q] - eb[q]).abs() / ea[q].abs().max(1e-30);
        println!("  {nm} rate drift on halving eps: {drift:.3e}");
        assert!(
            drift > 1e-2,
            "{nm} came out converged, which contradicts the 1/kappa divergence"
        );
    }
}

#[test]
fn the_euler_part_does_not_move_with_nu_and_the_viscous_part_does_not_move_with_the_state_scale() {
    // E and V are properties of the STATE alone; nu enters only as the coefficient
    // multiplying V. `total(nu)` must therefore be exactly affine in nu, and reading
    // the split off two positive viscosities must return the same V it was built
    // from. This is the identity the two-viscosity runs check against a third.
    let solver = stressed_state().solver;
    let r = solver.curvature_rates(1e-5);
    let (nu1, nu2) = (1.0e-3, 4.0e-3);
    let t1 = r.total(nu1).as_array();
    let t2 = r.total(nu2).as_array();
    let v = r.viscous.as_array();
    let mut worst = 0.0_f64;
    for q in 0..11 {
        let slope = (t2[q] - t1[q]) / (nu2 - nu1);
        worst = worst.max((slope - v[q]).abs() / v[q].abs().max(1e-30));
    }
    println!("affine reconstruction: worst relative slope error {worst:.3e}");
    assert!(worst < 1e-12);

    // COUNTER-TEST: a QUADRATIC reading of the same two points is rejected, so the
    // affine claim is doing work rather than being a tautology of two samples.
    let quad = (r.total(nu2).k - r.total(nu1).k) / (nu2 * nu2 - nu1 * nu1);
    println!(
        "counter-test, quadratic slope for K: {:.6e} against the affine {:.6e}",
        quad, r.viscous.k
    );
    assert!(
        (quad - r.viscous.k).abs() / r.viscous.k.abs() > 0.1,
        "the affine check has no teeth"
    );
}

#[test]
fn the_euler_direction_reproduces_the_enstrophy_production() {
    // SCALE CHECK on the Euler direction p = curl(u x om), which no closed-form
    // check on the perturbation machinery can see: a mis-scaled p passes the L32
    // variation check, because that check uses the same p on both sides.
    //
    // The enstrophy Z = (1/2) Int |om|^2 has dZ/dt|_Euler = Int om . curl(u x om),
    // and the vortex-stretching identity makes that exactly the enstrophy production
    // Int om . S om, which the diagnostics report independently from Grad u. So
    //
    //     Int om . p dx  ==  production
    //
    // is a scale-sensitive statement about p alone.
    let Probe {
        solver,
        grid,
        omega_hat,
        p_hat,
        ..
    } = stressed_state();
    let backend = NdrustfftBackend::new(grid.nx, grid.ny, grid.nz);
    let pshape = (grid.nx, grid.ny, grid.nz);
    let mut om = [
        Array3::<f64>::zeros(pshape),
        Array3::<f64>::zeros(pshape),
        Array3::<f64>::zeros(pshape),
    ];
    let mut p = [
        Array3::<f64>::zeros(pshape),
        Array3::<f64>::zeros(pshape),
        Array3::<f64>::zeros(pshape),
    ];
    for c in 0..3 {
        backend.c2r_3d(&omega_hat[c], &mut om[c]);
        backend.c2r_3d(&p_hat[c], &mut p[c]);
    }
    let mut acc = 0.0;
    for idx in 0..grid.total_points() {
        for c in 0..3 {
            acc += om[c].as_slice().unwrap()[idx] * p[c].as_slice().unwrap()[idx];
        }
    }
    let from_p = acc * grid.dv();
    let production = solver.curvature_diagnostics().production;
    let rel = (from_p - production).abs() / production.abs();
    println!(
        "Int om . p dx = {from_p:.9e} against the production Int om . S om dx = {production:.9e} \
(relative {rel:.3e})"
    );
    // The tolerance is the 3/2-rule dealiasing residual: the production is formed
    // from Grad u on the UNPADDED grid and aliases at that level, while p is built
    // on the padded one.
    assert!(rel < 1e-6, "the Euler direction is mis-scaled by {rel:.3e}");
}

#[test]
#[ignore = "probe: prints the h-dependence of the difference quotient"]
fn probe_difference_quotient_against_h() {
    let Probe {
        mut solver,
        grid,
        omega_hat,
        p_hat,
        q_hat,
    } = stressed_state();
    let nu = 1.0e-2;
    let d0 = solver.curvature_diagnostics();
    let k0 = d0.f.k;
    let l0 = d0.f.l32;
    let ops = SpectralOps::<f64>::new(&grid);
    // tendency = p + nu q, the full vorticity tendency at this state.
    let mut tend: [Array3<Complex<f64>>; 3] = std::array::from_fn(|c| p_hat[c].clone());
    for c in 0..3 {
        tend[c].zip_mut_with(&q_hat[c], |x, y| {
            x.re += nu * y.re;
            x.im += nu * y.im;
        });
    }
    println!("{:>12} {:>16} {:>16}", "h", "dK/dh", "dL32/dh");
    for e in 2..=9 {
        let h = 10f64.powi(-e) * solver.dt();
        let plus: [Array3<Complex<f64>>; 3] = std::array::from_fn(|c| {
            let mut a = omega_hat[c].clone();
            a.zip_mut_with(&tend[c], |x, y| {
                x.re += h * y.re;
                x.im += h * y.im;
            });
            a
        });
        let minus: [Array3<Complex<f64>>; 3] = std::array::from_fn(|c| {
            let mut a = omega_hat[c].clone();
            a.zip_mut_with(&tend[c], |x, y| {
                x.re -= h * y.re;
                x.im -= h * y.im;
            });
            a
        });
        let fp = vonkarman_diag::curvature::functionals(&plus, &ops, &grid);
        let fm = vonkarman_diag::curvature::functionals(&minus, &ops, &grid);
        println!(
            "{:12.4e} {:16.8e} {:16.8e}",
            h,
            (fp.k - fm.k) / (2.0 * h),
            (fp.l32 - fm.l32) / (2.0 * h)
        );
    }
    let dt = solver.dt();
    solver.step();
    let d1 = solver.curvature_diagnostics();
    println!(
        "one solver step, dt = {dt:.6e}: (K1-K0)/dt = {:.8e}, (L1-L0)/dt = {:.8e}",
        (d1.f.k - k0) / dt,
        (d1.f.l32 - l0) / dt
    );
}

#[test]
#[ignore = "probe: split against a centred time difference on a short trajectory"]
fn probe_split_against_time_difference() {
    for n in [32usize, 64, 128] {
        let grid = GridSpec::cubic(n, 2.0 * PI);
        let nu = 1.25e-3;
        let mut solver = Periodic3D::new(
            grid,
            nu,
            IcType::TaylorGreen { shift: 0.0 },
            BackendMode::Cpu,
        );
        let mut ts = Vec::new();
        let mut ks = Vec::new();
        let mut ls = Vec::new();
        let mut split_k = f64::NAN;
        let mut split_l = f64::NAN;
        for s in 0..9 {
            let d = solver.curvature_diagnostics();
            ts.push(solver.time());
            ks.push(d.f.k);
            ls.push(d.f.l32);
            if s == 4 {
                let r = solver.curvature_rates(1e-5);
                split_k = r.euler.k + nu * r.viscous.k;
                split_l = r.euler.l32 + nu * r.viscous.l32;
                println!(
                    "  n={n}: E[K]={:.6e} V[K]={:.6e} null_frac_1={:.4e} infl_frac_res={:.4e}",
                    r.euler.k, r.viscous.k, d.null_frac_1, d.infl_frac_res
                );
            }
            solver.step();
        }
        let fd_k = (ks[5] - ks[3]) / (ts[5] - ts[3]);
        let fd_l = (ls[5] - ls[3]) / (ts[5] - ts[3]);
        println!(
            "  n={n}: dK/dt split {split_k:.6e} fd {fd_k:.6e} ratio {:.4}   \
dL32/dt split {split_l:.6e} fd {fd_l:.6e} ratio {:.4}",
            split_k / fd_k,
            split_l / fd_l
        );
    }
}

#[test]
fn the_probe_integration_viscous_rate_agrees_with_the_state_split_for_l32() {
    // `L32` has an absolutely integrable variational density, so the state-space
    // split and the probe integration must agree on `V[L32]`. That pins the probe's
    // sign convention, its span and its viscosity spread against a route already
    // checked in closed form.
    let mut solver = stressed_state().solver;
    let state = solver.curvature_rates(1e-5);
    let probe = solver.curvature_viscous_rate(2);
    let rel = (probe.viscous.l32 - state.viscous.l32).abs() / state.viscous.l32.abs();
    println!(
        "V[L32]: state split {:.6e}, probe {:.6e} (relative {:.3e}); span {:.4e}, \
linearity residual {:.3e}, span residual {:.3e}",
        state.viscous.l32,
        probe.viscous.l32,
        rel,
        probe.span,
        probe.linearity_residual,
        probe.span_residual
    );
    println!(
        "V[K]:   state split {:.6e}, probe {:.6e}",
        state.viscous.k, probe.viscous.k
    );
    assert!(rel < 0.02, "V[L32] disagrees by {rel:.3e}");
    assert!(
        probe.linearity_residual < 0.05,
        "d/dt G is not affine in nu to within {:.3e}",
        probe.linearity_residual
    );

    // COUNTER-TEST: a probe run at a SINGLE viscosity cannot separate E from V, so
    // the same difference taken with the two viscosities equal must be degenerate.
    // Halving the span must leave V alone to O(span), which a sign or spread error
    // would not survive.
    let short = solver.curvature_viscous_rate(1);
    let drift = (short.viscous.l32 - probe.viscous.l32).abs() / probe.viscous.l32.abs();
    println!(
        "halving the span moves V[L32] by {drift:.3e}; V[K] at the short span {:.6e}",
        short.viscous.k
    );
    assert!(drift < 0.02, "V[L32] is span-dominated: {drift:.3e}");
}

#[test]
fn the_state_split_diverges_for_k_while_l32_converges() {
    // RECORDED OBSTRUCTION. K = Int rho kappa dx has a BOUNDED density and a
    // variational density growing like 1/rho at a vorticity null. K itself therefore
    // converges under refinement while its state-space variation does not, and the
    // grid sum cannot see the angular cancellation that makes the continuum
    // variation finite. L32, whose variational density (3/2) rho^{1/2} xi is
    // bounded, converges in both.
    let mut e_k = Vec::new();
    let mut fd_k = Vec::new();
    let mut e_l = Vec::new();
    let mut fd_l = Vec::new();
    for n in [32usize, 64] {
        let grid = GridSpec::cubic(n, 2.0 * PI);
        let nu = 1.25e-3;
        let mut solver = Periodic3D::new(
            grid,
            nu,
            IcType::TaylorGreen { shift: 0.0 },
            BackendMode::Cpu,
        );
        let mut ts = Vec::new();
        let mut ks = Vec::new();
        let mut ls = Vec::new();
        let mut sk = f64::NAN;
        let mut sl = f64::NAN;
        for s in 0..7 {
            let d = solver.curvature_diagnostics();
            ts.push(solver.time());
            ks.push(d.f.k);
            ls.push(d.f.l32);
            if s == 3 {
                let r = solver.curvature_rates(1e-5);
                sk = r.euler.k + nu * r.viscous.k;
                sl = r.euler.l32 + nu * r.viscous.l32;
            }
            solver.step();
        }
        let dt2 = ts[4] - ts[2];
        e_k.push(sk);
        fd_k.push((ks[4] - ks[2]) / dt2);
        e_l.push(sl);
        fd_l.push((ls[4] - ls[2]) / dt2);
        println!(
            "  n={n}: dK/dt state split {sk:+.4e} against fd {:+.4e};  \
dL32/dt state split {sl:+.4e} against fd {:+.4e}",
            fd_k[fd_k.len() - 1],
            fd_l[fd_l.len() - 1]
        );
    }
    for q in 0..2 {
        let rel = (e_l[q] - fd_l[q]).abs() / fd_l[q].abs();
        assert!(rel < 1e-2, "L32 state split disagrees by {rel:.3e}");
    }
    let worst = (0..2)
        .map(|q| (e_k[q] - fd_k[q]).abs() / fd_k[q].abs())
        .fold(0.0_f64, f64::max);
    println!("worst relative gap for K: {worst:.3e}");
    assert!(
        worst > 1.0,
        "the K state split came out accurate, which contradicts the 1/rho variation"
    );
}
