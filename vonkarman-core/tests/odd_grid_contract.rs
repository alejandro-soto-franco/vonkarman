use ndarray::Array3;
use num_complex::Complex;
use std::f64::consts::TAU;
use vonkarman_core::{GridSpec, SpectralOps};

#[test]
fn full_axis_signed_indices_and_unpaired_highest_mode() {
    for (n, expected) in [
        (1, vec![0.]),
        (5, vec![0., 1., 2., -2., -1.]),
        (6, vec![0., 1., 2., -3., -2., -1.]),
        (7, vec![0., 1., 2., 3., -3., -2., -1.]),
    ] {
        let g = GridSpec::cubic(n, TAU);
        let s = SpectralOps::<f64>::new(&g);
        assert_eq!(s.kx.to_vec(), expected);
        assert_eq!(s.ky.to_vec(), expected);
    }
}
#[test]
fn leray_uses_the_physical_odd_mode() {
    let grid = GridSpec::cubic(5, TAU);
    let s = SpectralOps::<f64>::new(&grid);
    let mut u = std::array::from_fn(|_| Array3::zeros(grid.spectral_shape()));
    u[0][[2, 1, 0]] = Complex::new(1., 0.);
    u[1][[2, 1, 0]] = Complex::new(2., 0.);
    s.leray_project(&mut u);
    let a = u[0][[2, 1, 0]].re;
    let b = u[1][[2, 1, 0]].re;
    assert!(
        (a + 0.6).abs() < 1e-14 && (b - 1.2).abs() < 1e-14,
        "physical k=(2,1,0), got ({a},{b})"
    );
    assert!((2. * a + b).abs() < 1e-14);
    let projected = u.clone();
    s.leray_project(&mut u);
    assert!(u.iter().zip(projected.iter()).all(|(a, b)| {
        a.iter()
            .zip(b.iter())
            .all(|(x, y)| (*x - *y).norm() < 1e-14)
    }));
}
