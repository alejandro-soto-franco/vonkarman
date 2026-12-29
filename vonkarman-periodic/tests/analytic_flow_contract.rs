//! Independent canonical 2π-domain Navier–Stokes witnesses, at non-Nyquist modes.
use ndarray::Array3;
use num_complex::Complex;
use std::f64::consts::TAU;
use vonkarman_core::{GridSpec, SpectralOps, domain::Domain};
use vonkarman_fft::{BackendMode, FftBackend, NdrustfftBackend};
use vonkarman_periodic::{
    IcType, Periodic3D, ic::taylor_green_shifted, nonlinear::compute_nonlinear,
};

#[test]
fn taylor_green_projected_initial_acceleration() {
    // Exact pressure p=(cos(2x)+cos(2y))*(2+cos(2z))/16, modulo a constant.
    // This checks the actual curl/cross-product/dealias/projection pipeline.
    for n in [9, 12] {
        let grid = GridSpec::cubic(n, TAU);
        let op = SpectralOps::<f64>::new(&grid);
        let fft = NdrustfftBackend::new(n, n, n);
        let pg = grid.padded_3half();
        let padded = NdrustfftBackend::new(pg.nx, pg.ny, pg.nz);
        for shift in [0.0, 0.125, 0.5] {
            let v = taylor_green_shifted::<f64>(&grid, shift);
            let mut u: [Array3<Complex<f64>>; 3] =
                std::array::from_fn(|_| Array3::zeros(grid.spectral_shape()));
            for (physical, spectral) in v.data.iter().zip(u.iter_mut()) {
                fft.r2c_3d(physical, spectral);
            }
            let mut rhs = std::array::from_fn(|_| Array3::zeros(grid.spectral_shape()));
            compute_nonlinear(&op, &fft, &padded, &grid, &u, &mut rhs);
            let mut physical: [Array3<f64>; 3] = std::array::from_fn(|_| Array3::zeros((n, n, n)));
            for (spectral, real) in rhs.iter().zip(physical.iter_mut()) {
                fft.c2r_3d(spectral, real);
            }
            let h = TAU / n as f64;
            let mut err = 0.0_f64;
            for i in 0..n {
                let x = (i as f64 + shift) * h;
                for j in 0..n {
                    let y = (j as f64 + shift) * h;
                    for k in 0..n {
                        let z = (k as f64 + shift) * h;
                        let expected = [
                            -(2.0 * x).sin() * (2.0 * z).cos() / 8.0,
                            -(2.0 * y).sin() * (2.0 * z).cos() / 8.0,
                            ((2.0 * x).cos() + (2.0 * y).cos()) * (2.0 * z).sin() / 8.0,
                        ];
                        for (actual, reference) in physical.iter().zip(expected) {
                            err = err.max((actual[[i, j, k]] - reference).abs());
                        }
                    }
                }
            }
            let mean_square =
                |a: &Array3<f64>| a.iter().map(|v| v * v).sum::<f64>() / grid.total_points() as f64;
            assert!(err < 1e-11, "n={n} shift={shift} rhs max error={err:e}");
            assert!((physical.iter().map(mean_square).sum::<f64>() - 1.0 / 64.0).abs() < 1e-12);
            assert!((mean_square(&physical[2]) - 1.0 / 128.0).abs() < 1e-12);
            eprintln!("Taylor–Green nonlinear witness n={n}, shift={shift}: max error={err:e}");
        }
    }
}

#[test]
fn abc_beltrami_exact_decay_in_actual_solver() {
    // On the canonical domain, curl u=u and Δu=-u.
    // ETD handles the linear decay up to roundoff. Check every spectral mode.
    for n in [9, 12] {
        let grid = GridSpec::cubic(n, TAU);
        let nu = 0.075;
        let mut solver = Periodic3D::new(
            grid,
            nu,
            IcType::Abc {
                a: 0.7,
                b: 1.1,
                c: 0.4,
            },
            BackendMode::Cpu,
        );
        let initial = solver.u_hat().clone();
        let e0 = solver.energy();
        assert!((e0 - (0.7_f64.powi(2) + 1.1_f64.powi(2) + 0.4_f64.powi(2)) / 2.0).abs() < 1e-12);
        for _ in 0..4 {
            solver.step();
            let factor = (-nu * solver.time()).exp();
            assert!(solver.time() > 0.0 && factor.is_finite());
            let mut error = 0.0_f64;
            for (actual, original) in solver.u_hat().iter().zip(initial.iter()) {
                for (a, b) in actual.iter().zip(original.iter()) {
                    error = error.max((*a - *b * factor).norm() / grid.total_points() as f64);
                }
            }
            assert!(
                error < 1e-11,
                "n={n} t={} modal error={error:e}",
                solver.time()
            );
            assert!((solver.energy() - e0 * factor * factor).abs() < 1e-11);
            eprintln!(
                "ABC exact decay n={n}, t={}: max modal error={error:e}",
                solver.time()
            );
        }
    }
}

#[test]
fn taylor_green_null_diagnostic_odd_and_non_power_of_two() {
    for n in [5, 6, 9, 10] {
        let grid = GridSpec::cubic(n, TAU);
        let half = Periodic3D::new(
            grid,
            0.01,
            IcType::TaylorGreen { shift: 0.5 },
            BackendMode::Cpu,
        )
        .frame_diagnostics();
        let eighth = Periodic3D::new(
            grid,
            0.01,
            IcType::TaylorGreen { shift: 0.125 },
            BackendMode::Cpu,
        )
        .frame_diagnostics();
        assert!(
            half.min_vorticity < 1e-12 && half.null_is_collocated(),
            "n={n}: half-cell misses expected null: magnitude={}, margin={}",
            half.min_vorticity,
            half.null_cell_margin
        );
        assert!(
            eighth.min_vorticity > 1e-6 && !eighth.null_is_collocated(),
            "n={n}: eighth-cell diagnostic margin {} |omega| {}",
            eighth.null_cell_margin,
            eighth.min_vorticity
        );
        assert!((half.enstrophy - eighth.enstrophy).abs() < 1e-12);
        eprintln!(
            "null regression n={n}: half={}, eighth={}, margin={}",
            half.min_vorticity, eighth.min_vorticity, eighth.null_cell_margin
        );
    }
}

#[test]
fn degenerate_null_warning_is_scale_relative() {
    use vonkarman_periodic::frame_diagnostics_uhat;
    // A purely relative numerical floor must not depend on the velocity unit.
    let grid = GridSpec::cubic(5, TAU);
    let ops = SpectralOps::<f64>::new(&grid);
    for (shift, expected_collocated) in [(0.5, true), (0.125, false)] {
        let solver = Periodic3D::new(grid, 0.01, IcType::TaylorGreen { shift }, BackendMode::Cpu);
        for factor in [1e-6, 1.0, 1e6] {
            let scaled = solver.u_hat().clone().map(|a| a.mapv(|v| v * factor));
            let report = frame_diagnostics_uhat(&scaled, &ops, &grid, 0.01, 0.0, 0);
            assert_eq!(
                report.null_is_collocated(),
                expected_collocated,
                "shift={shift}, factor={factor}: magnitude={}, margin={}",
                report.min_vorticity,
                report.null_cell_margin
            );
        }
    }
}
