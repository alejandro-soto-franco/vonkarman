use ndarray::Array3;
use num_complex::Complex;
use std::f64::consts::TAU;
use vonkarman_core::{GridSpec, SpectralOps};
use vonkarman_fft::{FftBackend, NdrustfftBackend};
use vonkarman_periodic::ic::random_isotropic;

#[test]
fn random_real_field_preserves_energy_and_divergence() {
    for n in [5, 8, 9] {
        let g = GridSpec::cubic(n, TAU);
        let backend = NdrustfftBackend::new(n, n, n);
        let spec = SpectralOps::<f64>::new(&g);
        for seed in [0, 42] {
            let target = 0.5;
            let data = random_isotropic(&g, 3.0, target, seed, &backend);
            let energy = data
                .data
                .iter()
                .map(|a| a.iter().map(|x| x * x).sum::<f64>())
                .sum::<f64>()
                / (2. * g.total_points() as f64);
            assert!(
                (energy - target).abs() < 1e-12,
                "n={n}, seed={seed}, energy={energy}"
            );
            let mut u: [Array3<Complex<f64>>; 3] =
                std::array::from_fn(|_| Array3::zeros(g.spectral_shape()));
            for (physical, spectral) in data.data.iter().zip(u.iter_mut()) {
                backend.r2c_3d(physical, spectral);
            }
            let mut residual: f64 = 0.;
            let (nx, ny, nz) = g.spectral_shape();
            for i in 0..nx {
                for j in 0..ny {
                    for k in 0..nz {
                        let dot = spec.kx[i] * u[0][[i, j, k]]
                            + spec.ky[j] * u[1][[i, j, k]]
                            + spec.kz[k] * u[2][[i, j, k]];
                        residual = residual.max(dot.norm() / g.total_points() as f64);
                    }
                }
            }
            assert!(
                residual < 1e-12,
                "n={n}, seed={seed}, divergence={residual}"
            );
        }
    }
}
