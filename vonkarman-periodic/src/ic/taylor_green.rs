use vonkarman_core::field::{GridSpec, VectorField};
use vonkarman_core::float::Float;

/// Taylor–Green vortex initial condition:
///   u = ( sin(x) cos(y) cos(z), -cos(x) sin(y) cos(z), 0 )
///
/// Standard benchmark for pseudospectral NS solvers. On the canonical
/// 2π cube, E(0)=1/8 and E′(0)=-6ν E(0). The exponential
/// E(0) exp(-6νt) is only a short-time linear reference: nonlinear
/// evolution immediately generates additional modes.
///
/// # Vorticity nulls sit on grid nodes
///
/// The vorticity of this datum is
///   omega = ( -cos(x) sin(y) sin(z), -sin(x) cos(y) sin(z), 2 sin(x) sin(y) cos(z) ),
/// which vanishes on the planes `z = 0` and `z = pi` wherever `sin(x)` or
/// `sin(y)` also vanishes, so on the whole lines `x in {0, pi}` and
/// `y in {0, pi}` of those planes. On a uniform periodic mesh with an even
/// `n` those are all mesh points, so a null is evaluated at the singularity
/// of every direction-field quantity.
///
/// What comes back is a plausible number that is entirely quadrature
/// artefact: at 128^3 the geodesic curvature of a vortex line read of order
/// `1e16` at the node-collocated nulls and swamped every quantity weighted
/// by a low power of `|omega|`. A functional's near-null share returned
/// exactly `1.0000`, the diagnostic reading itself.
///
/// [`taylor_green_shifted`] evaluates the same field off the mesh points
/// and can remove initial collocation (see its shift conditions).
/// `vonkarman_diag::FrameDiagnostics` reports
/// `min_vorticity`, `null_cell_margin` and `null_fraction` on every frame,
/// so the condition is visible in the output.
///
/// The hazard extends to any symmetric datum whose critical points land
/// on mesh points; Taylor–Green is the common one.
pub fn taylor_green<F: Float>(grid: &GridSpec) -> VectorField<F> {
    taylor_green_shifted(grid, 0.0)
}

/// [`taylor_green`] sampled at `x_i = (i + shift) h`, in cells.
///
/// `shift = 0` reproduces the canonical datum, including its node nulls.
/// On the canonical 2π-periodic cube, `shift = 0.125` avoids every initial
/// coordinate multiple of π/2: 8i+1=2Nm would equate an odd and an even
/// integer. Every sine and cosine factor in the analytic vorticity is
/// therefore nonzero. This works independently for each axis count.
/// Half-cell shift is not universal: odd N samples π, and N=2 mod 4
/// samples π/2, both producing genuine nulls when all axes coincide.
///
/// On a cubic N³ mesh, let s = sin(π/(4N)). All sine/cosine factors
/// have magnitude at least s, and either |cos x| or |sin x| is at
/// least 1/√2, so one of omega_x or omega_y has magnitude ≥ s²/√2.
/// The first node gives |omega| = √6 cos(π/(4N)) s². Thus the minimum
/// exact initial magnitude is Θ(N⁻²), rather than bounded uniformly.
/// This does not guarantee finite numerical clearance, later dynamical
/// null avoidance, or anything for arbitrary physical periods.
/// Keep the solver's null diagnostics active. Translation invariance of
/// continuous energy and divergence applies on the canonical periodic cube.
pub fn taylor_green_shifted<F: Float>(grid: &GridSpec, shift: f64) -> VectorField<F> {
    let mut v = VectorField::zeros(*grid);
    let nx = grid.nx;
    let ny = grid.ny;
    let nz = grid.nz;
    let lx = F::from_f64(grid.lx);
    let ly = F::from_f64(grid.ly);
    let lz = F::from_f64(grid.lz);
    let fnx = F::from_f64(nx as f64);
    let fny = F::from_f64(ny as f64);
    let fnz = F::from_f64(nz as f64);

    for i in 0..nx {
        let x = F::from_f64(i as f64 + shift) * lx / fnx;
        let (sx, cx) = x.sin_cos();
        for j in 0..ny {
            let y = F::from_f64(j as f64 + shift) * ly / fny;
            let (sy, cy) = y.sin_cos();
            for k in 0..nz {
                let z = F::from_f64(k as f64 + shift) * lz / fnz;
                let cz = z.cos();
                v.data[0][[i, j, k]] = sx * cy * cz;
                v.data[1][[i, j, k]] = -(cx * sy * cz);
                v.data[2][[i, j, k]] = F::ZERO;
            }
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use vonkarman_core::field::GridSpec;

    /// The analytic vorticity of the datum, evaluated where the mesh reads
    /// it. Independent of the solver, so this states the collocation as a
    /// property of the initial condition and not of a transform.
    fn min_vorticity_magnitude(n: usize, shift: f64) -> f64 {
        let h = 2.0 * std::f64::consts::PI / n as f64;
        let mut min = f64::INFINITY;
        for i in 0..n {
            let x = (i as f64 + shift) * h;
            for j in 0..n {
                let y = (j as f64 + shift) * h;
                for k in 0..n {
                    let z = (k as f64 + shift) * h;
                    let wx = -x.cos() * y.sin() * z.sin();
                    let wy = -x.sin() * y.cos() * z.sin();
                    let wz = 2.0 * x.sin() * y.sin() * z.cos();
                    min = min.min((wx * wx + wy * wy + wz * wz).sqrt());
                }
            }
        }
        min
    }

    /// The reported defect. Every direction-field quantity divides by
    /// `|omega|`, so a null AT a mesh point is evaluated at the singularity
    /// and returns quadrature artefact.
    #[test]
    fn the_canonical_datum_puts_a_null_exactly_on_a_node() {
        for n in [16, 32, 64, 128] {
            let min = min_vorticity_magnitude(n, 0.0);
            assert!(
                min < 1e-14,
                "n={n}: expected a node-collocated null, min |omega| = {min:e}"
            );
        }
    }

    /// The half-cell recommendation fails on odd N and N=2 mod 4.
    #[test]
    fn half_cell_is_not_universal() {
        for n in [5, 6, 7, 9, 10, 11, 15, 17] {
            assert!(min_vorticity_magnitude(n, 0.5) < 1e-12, "n={n}");
        }
        for n in [8, 12, 16, 32] {
            assert!(min_vorticity_magnitude(n, 0.5) > 1e-6, "n={n}");
        }
    }

    #[test]
    fn eighth_cell_clears_initial_canonical_nulls() {
        for n in [5, 6, 7, 8, 9, 10, 11, 12, 15, 16, 17, 32, 64, 128] {
            let min = min_vorticity_magnitude(n, 0.125);
            let theta = std::f64::consts::PI / (4.0 * n as f64);
            let s2 = theta.sin().powi(2);
            let lower = s2 / 2.0_f64.sqrt();
            let upper = 6.0_f64.sqrt() * theta.cos() * s2;
            assert!(
                min >= lower - 1e-14 && min <= upper + 1e-14,
                "n={n}: min |omega|={min:e}, bounds [{lower:e},{upper:e}]"
            );
        }
    }

    /// The shift translates where the field is read and leaves the field
    /// alone, so the analytic energy is unchanged.
    #[test]
    fn a_shift_leaves_the_energy_alone() {
        let grid = GridSpec::cubic(32, 2.0 * std::f64::consts::PI);
        let energy = |shift: f64| {
            let v = taylor_green_shifted::<f64>(&grid, shift);
            let dv = grid.dv();
            let vol = grid.lx * grid.ly * grid.lz;
            let mut e = 0.0_f64;
            for i in 0..grid.nx {
                for j in 0..grid.ny {
                    for k in 0..grid.nz {
                        e += (v.x()[[i, j, k]].powi(2)
                            + v.y()[[i, j, k]].powi(2)
                            + v.z()[[i, j, k]].powi(2))
                            * dv;
                    }
                }
            }
            e * 0.5 / vol
        };
        for shift in [0.125, 0.25, 0.5, 0.75] {
            assert!(
                (energy(shift) - 0.125).abs() < 1e-6,
                "shift {shift}: energy {} != 1/8",
                energy(shift)
            );
        }
    }

    #[test]
    fn taylor_green_divergence_free() {
        let grid = GridSpec::cubic(16, 2.0 * std::f64::consts::PI);
        let v = taylor_green::<f64>(&grid);
        for val in v.z().iter() {
            assert!(val.abs() < 1e-14, "w should be zero, got {val}");
        }
    }

    #[test]
    fn taylor_green_energy() {
        let grid = GridSpec::cubic(32, 2.0 * std::f64::consts::PI);
        let v = taylor_green::<f64>(&grid);
        let dv = grid.dv();
        let vol = grid.lx * grid.ly * grid.lz;
        let mut energy = 0.0_f64;
        for i in 0..grid.nx {
            for j in 0..grid.ny {
                for k in 0..grid.nz {
                    let u2 = v.x()[[i, j, k]].powi(2)
                        + v.y()[[i, j, k]].powi(2)
                        + v.z()[[i, j, k]].powi(2);
                    energy += u2 * dv;
                }
            }
        }
        energy *= 0.5 / vol;
        // Analytical: E = 1/8 for u = (sin(x)cos(y)cos(z), -cos(x)sin(y)cos(z), 0) on [0,2pi]^3
        let expected = 0.125;
        assert!(
            (energy - expected).abs() < 1e-6,
            "energy = {energy}, expected {expected}"
        );
    }
}
