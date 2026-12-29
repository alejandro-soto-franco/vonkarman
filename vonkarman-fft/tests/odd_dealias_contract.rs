use ndarray::Array3;
use num_complex::Complex;
use std::f64::consts::TAU;
use vonkarman_core::GridSpec;
use vonkarman_fft::dealiased::dealiased_cross_product;
use vonkarman_fft::{FftBackend, NdrustfftBackend};

#[test]
fn odd_grid_padding_retains_low_product_mode() {
    let n = 5;
    let grid = GridSpec::cubic(n, TAU);
    let pg = grid.padded_3half();
    let backend = NdrustfftBackend::new(n, n, n);
    let padded = NdrustfftBackend::new(pg.nx, pg.ny, pg.nz);
    let mut u: [Array3<Complex<f64>>; 3] =
        std::array::from_fn(|_| Array3::zeros(grid.spectral_shape()));
    let mut omega = u.clone();
    let mut result = u.clone();
    let cos2 = Array3::from_shape_fn((n, n, n), |(i, _, _)| {
        (2. * TAU * i as f64 / n as f64).cos()
    });
    let cos1 = Array3::from_shape_fn((n, n, n), |(i, _, _)| (TAU * i as f64 / n as f64).cos());
    backend.r2c_3d(&cos2, &mut u[1]);
    backend.r2c_3d(&cos1, &mut omega[2]);
    dealiased_cross_product(&backend, &padded, &grid, &u, &omega, &mut result);
    let expected = grid.total_points() as f64 / 4.;
    for i in 0..n {
        let want = if i == 1 || i == n - 1 { expected } else { 0. };
        assert!(
            (result[0][[i, 0, 0]] - Complex::new(want, 0.)).norm() < 1e-10,
            "mode {i}: {:?}, want {want}",
            result[0][[i, 0, 0]]
        );
    }
}
