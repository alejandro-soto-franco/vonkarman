use ndarray::Array3;
use num_complex::Complex;
use std::f64::consts::{PI, TAU};
use vonkarman_core::{GridSpec, SpectralOps};
use vonkarman_diag::spectrum::energy_spectrum;
use vonkarman_fft::{FftBackend, NdrustfftBackend};

fn check_cosine(grid: GridSpec, k: [usize; 3]) {
    let ops = SpectralOps::<f64>::new(&grid);
    let backend = NdrustfftBackend::new(grid.nx, grid.ny, grid.nz);
    let physical = Array3::from_shape_fn((grid.nx, grid.ny, grid.nz), |(i, j, l)| {
        (TAU * (k[0] as f64 * i as f64 / grid.nx as f64
            + k[1] as f64 * j as f64 / grid.ny as f64
            + k[2] as f64 * l as f64 / grid.nz as f64))
            .cos()
    });
    let mut u: [Array3<Complex<f64>>; 3] =
        std::array::from_fn(|_| Array3::zeros(grid.spectral_shape()));
    backend.r2c_3d(&physical, &mut u[0]);
    let expected = 0.5 * physical.iter().map(|x| x * x).sum::<f64>() / grid.total_points() as f64;
    let (_, s) = energy_spectrum(&u, &ops, &grid);
    let actual = s.iter().sum::<f64>();
    assert!(
        (actual - expected).abs() < 1e-12,
        "physical={expected}, spectral={actual}"
    );
}

#[test]
fn odd_last_r2c_plane_is_not_nyquist() {
    check_cosine(GridSpec::cubic(5, TAU), [0, 0, 2]);
}

#[test]
fn shell_extent_uses_physical_wavenumbers() {
    check_cosine(GridSpec::cubic(8, PI), [3, 3, 0]);
}

#[test]
fn rectangular_nonunit_box_energy_is_complete() {
    check_cosine(
        GridSpec {
            nx: 7,
            ny: 8,
            nz: 5,
            lx: PI,
            ly: TAU,
            lz: PI / 2.,
        },
        [3, 3, 2],
    );
}

#[test]
fn modal_dissipation_does_not_round_the_radius() {
    use vonkarman_diag::{dissipation_spectrum, modal_dissipation_spectrum};
    let n = 8;
    let grid = GridSpec::cubic(n, TAU);
    let ops = SpectralOps::<f64>::new(&grid);
    let backend = NdrustfftBackend::new(n, n, n);
    let physical = Array3::from_shape_fn((n, n, n), |(i, j, _)| {
        (TAU * (i + j) as f64 / n as f64).cos()
    });
    let mut u: [Array3<Complex<f64>>; 3] =
        std::array::from_fn(|_| Array3::zeros(grid.spectral_shape()));
    backend.r2c_3d(&physical, &mut u[2]);
    let nu = 0.125;
    let (shells, energy) = energy_spectrum(&u, &ops, &grid);
    let (s2, exact) = modal_dissipation_spectrum(&u, &ops, &grid, nu);
    assert_eq!(shells, s2);
    assert!((exact.iter().sum::<f64>() - nu).abs() < 1e-12);
    assert!(
        (dissipation_spectrum(&shells, &energy, nu)
            .iter()
            .sum::<f64>()
            - nu / 2.)
            .abs()
            < 1e-12
    );
}
