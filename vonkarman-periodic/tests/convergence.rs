//! Taylor–Green short-time energy smoke test and Parseval checks.
//! The nonlinear exact RHS and ABC finite-time witnesses are tested separately.

#![allow(clippy::needless_range_loop)]

use ndarray::Array3;
use vonkarman_core::domain::Domain;
use vonkarman_core::field::GridSpec;
use vonkarman_fft::{BackendMode, FftBackend, NdrustfftBackend};
use vonkarman_periodic::{IcType, Periodic3D};

/// Relative distance to the linear short-time energy reference.
/// E(0)=1/8 and E′(0)=-6νE(0) on the canonical cube.
/// This is not an exact finite-time solution or a convergence-rate oracle.
fn energy_error(solver: &dyn Domain<f64>, nu: f64) -> f64 {
    let t = solver.time();
    let e0 = 0.125; // TG analytical E0
    let expected = e0 * (-6.0 * nu * t).exp();
    let actual = solver.energy();
    (actual - expected).abs() / expected
}

#[test]
fn short_time_energy_smoke_taylor_green() {
    // Use high viscosity and short time so the linear reference is useful.
    let nu = 0.1; // Re = 10 (strongly viscous, nonlinear term small)
    let t_final = 0.1; // Very short time
    let grid_sizes = [8, 16, 32, 64];
    let mut errors = Vec::new();

    for &n in &grid_sizes {
        let grid = GridSpec::cubic(n, 2.0 * std::f64::consts::PI);
        let mut solver = Periodic3D::new(
            grid,
            nu,
            IcType::TaylorGreen { shift: 0.0 },
            BackendMode::Cpu,
        );

        while solver.time() < t_final {
            solver.step();
        }

        let err = energy_error(&solver, nu);
        eprintln!(
            "N={n:>4}: energy error = {err:.6e} (t={:.4})",
            solver.time()
        );
        errors.push((n, err));
    }

    // Smoke gate only: no grid-dependent blowup relative to the linear reference.
    for &(n, err) in &errors {
        assert!(
            err < 0.05,
            "energy-reference deviation too large at N={n}: {err:.3e}"
        );
    }
}

#[test]
fn parseval_identity_all_grid_sizes() {
    let nu = 0.01;
    let grid_sizes = [8, 9, 12, 16, 32];

    for &n in &grid_sizes {
        let grid = GridSpec::cubic(n, 2.0 * std::f64::consts::PI);
        let solver = Periodic3D::new(
            grid,
            nu,
            IcType::TaylorGreen { shift: 0.0 },
            BackendMode::Cpu,
        );
        let fft = NdrustfftBackend::new(n, n, n);
        let u_hat = solver.u_hat();

        // Spectral energy (from u_hat, R2C weighting)
        let (snx, sny, snz) = grid.spectral_shape();
        let ntot = (n * n * n) as f64;
        let mut e_spectral = 0.0;
        for c in 0..3 {
            for ix in 0..snx {
                for iy in 0..sny {
                    for iz in 0..snz {
                        let mag2 =
                            u_hat[c][[ix, iy, iz]].re.powi(2) + u_hat[c][[ix, iy, iz]].im.powi(2);
                        let weight = vonkarman_core::spectral_ops::r2c_weight(iz, n);
                        e_spectral += weight * mag2;
                    }
                }
            }
        }
        e_spectral *= 0.5 / (ntot * ntot);

        // Physical energy (from inverse FFT)
        let mut e_physical = 0.0;
        for c in 0..3 {
            let mut u_phys = Array3::<f64>::zeros((n, n, n));
            fft.c2r_3d(&u_hat[c], &mut u_phys);
            for val in u_phys.iter() {
                e_physical += val * val;
            }
        }
        e_physical *= 0.5 / ntot;

        let residual = (e_spectral - e_physical).abs() / e_spectral.max(1e-30);
        eprintln!("N={n}: Parseval residual = {residual:.3e}");
        assert!(
            residual < 1e-12,
            "Parseval violation at N={n}: spectral={e_spectral:.10e}, physical={e_physical:.10e}, residual={residual:.3e}"
        );
    }
}
