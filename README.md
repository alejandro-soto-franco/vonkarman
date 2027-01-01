# vonkarman

![Rust · Fluid mechanics](https://img.shields.io/badge/Rust-Fluid%20mechanics-26675f?style=flat-square)

Evolve an incompressible velocity field on the periodic three-torus and inspect its energy spectrum. The solver uses Fourier modes, $3/2$ zero padding for dealiasing and an ETD-RK4 time step. The tests compare the spectral operators with analytical modes.

[Quick start](#quick-start) · [Architecture](#architecture)

<img src="docs/readme/result.png" width="610" alt="Peak dissipation rises from 0.0103 at time 8.68 to 0.0113 at 8.81 as the grid doubles. The reference peak is about 0.0126 near time 9.">

The two simulations approach the [Brachet and van Rees reference peak](benchmarks/RESULTS.md#dissipation-peak) from below. Both axes use dimensionless quantities. [Figure source](docs/readme/result.tex)

<details>
<summary>Packages, documentation and build status</summary>

[![CI](https://github.com/alejandro-soto-franco/vonkarman/actions/workflows/ci.yml/badge.svg)](https://github.com/alejandro-soto-franco/vonkarman/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Rust](https://img.shields.io/badge/Rust-2024_edition-orange.svg)](https://www.rust-lang.org/)
![Crates](https://img.shields.io/badge/crates-6-blue)

</details>

## Overview

The 0.3.1 spectral correction fixes odd-grid frequency indexing, real-transform weighting, physical shell bounds and the conjugate symmetry of random initial fields. The corrected CPU contracts are tested against analytic Fourier modes; the optional [Tarskian](https://github.com/alejandro-soto-franco/tarskian) arithmetic receipt is in [verify/spectral_contract](verify/spectral_contract). These tests do not establish general Navier–Stokes regularity.

## Architecture

```
vonkarman/
  vonkarman-core/       Float trait, field types, SpectralOps, Domain trait
  vonkarman-fft/        FFT backends (ndrustfft CPU; cuFFT/VkFFT/FFTW planned)
  vonkarman-hermite/    Hermite basis + Gauss-Hermite quadrature + Ornstein-Uhlenbeck diagonal (similarity variables)
  vonkarman-periodic/   Periodic 3D pseudospectral solver (ETD-RK4 + RK4)
  vonkarman-diag/       Scalar diagnostics, energy spectrum, conservation audit
  vonkarman-io/         HDF5 snapshots
  vonkarman-bin/        CLI binary (TOML config, Parquet output)
  vonkarman-2d/         2D pseudospectral vorticity-streamfunction solver, dyes, penalised bluff bodies
```

## Quick start

```bash
cargo build --release

# Create an experiment config
cat > tg_re1600.toml << 'EOF'
[run]
name = "tg-re1600"
output_dir = "./output/tg-re1600"

[domain]
type = "periodic3d"
n = 128

[physics]
nu = 6.25e-4

[initial_condition]
type = "taylor-green"

[termination]
max_steps = 10000
max_time = 10.0
EOF

# Run the simulation
./target/release/vonkarman run --config tg_re1600.toml
```

DuckDB and Polars can query the output file `./output/tg-re1600/diagnostics.parquet`.

## Initial conditions

| IC | Description | Use |
|----|-------------|---------|
| Taylor–Green | $\sin(x)\cos(y)\cos(z)$ standard benchmark | Validation, energy decay |
| ABC/Beltrami | Eigenfunction of curl, $\nabla \times \mathbf{u} = \mathbf{u}$ | Helicity conservation |
| Anti-parallel tubes | Two Lamb–Oseen tubes with perturbation | Vortex reconnection |
| Kida–Pelz | Octahedral symmetry | Depletion, high-symmetry blowup |
| Random isotropic | Von Karman spectrum, Leray-projected | Developed turbulence |

### Vorticity nulls on mesh points

The unperturbed Taylor–Green datum places its vorticity nulls exactly on
the mesh points of a uniform periodic grid (including every grid origin). Every diagnostic
built from the vorticity direction field divides by $|\omega|$ and is
singular at a null. A node-collocated null is evaluated at the
singularity. At $32^3$ the direction energy $\langle|\nabla\xi|^2\rangle$
reads `1.96e29` there against `5.55` for the same field sampled a half cell
away.

`shift` samples the field at $x_i = (i + \mathrm{shift})h$, in cells. This
translates the initial field on the canonical 2π-periodic cube. An eighth-cell
shift avoids initial null collocation for every axis count:

```toml
[initial_condition]
type = "taylor-green"
shift = 0.125
```

`shift` defaults to `0` and reproduces the canonical benchmark with its
nulls. The half-cell shift used in the 32³ example above is not universal:
odd N and N=2 mod 4 can still sample initial zeros. No fixed shift
guarantees finite numerical clearance at every resolution or at later times.
Every frame reports `min_vorticity`, `null_cell_margin` and
`null_fraction`. A run whose margin falls below `1e-3` cells logs one
warning that names the condition. The margin is a first-order scalar
indicator, not an exact distance to the zero set; the diagnostic sets it to
zero at a sampled magnitude within 64 machine epsilons of the field maximum,
including degenerate nulls where the vorticity gradient also vanishes.

The hazard extends to any symmetric datum whose critical points land on
mesh points. Taylor–Green is the common case.

## Time integration

- ETD-RK4 (default) is exponential time differencing with Kassam–Trefethen contour integral $\varphi$-functions. It integrates the viscous term exactly and removes the stiffness at high wavenumbers.
- Classical RK4 is the standard fourth-order Runge–Kutta scheme for cross-validation. The stiff viscous term limits it to smaller timesteps.

## Diagnostics

Every timestep (tier 1):
- Kinetic energy, enstrophy, helicity, superhelicity
- Maximum vorticity magnitude $\|\boldsymbol{\omega}\|_\infty$
- Energy and helicity dissipation rates
- CFL number

Periodic (tier 2):
- Shell-averaged energy spectrum $E(k)$
- Compensated spectrum $k^{5/3} E(k)$
- Dissipation spectrum $2\nu k^2 E(k)$

The conservation audit runs on every run and flags energy increases and NaN.

## Snapshots

HDF5 snapshots store the full solver state:
- Physical-space velocity and vorticity
- Spectral coefficients (exact restart)
- Grid and physics metadata

## Precision

The solver runs in `f64`. The `Float` trait is the extension point for double-double (~31 digits), quad-double (~62 digits) and MPFR (arbitrary precision), none of which is implemented yet.

## Dependencies

- Rust 2024 edition
- ndarray, ndrustfft (pure-Rust FFT)
- Arrow + Parquet (diagnostics output)
- HDF5 (snapshots, via hdf5-metno)
- clap (CLI), toml (config), tracing (logging)

## Tests

```bash
# Unit tests (~75s)
cargo test --lib

# Full suite including integration tests (>10 min; use -p <crate> for a single crate)
cargo test
```

Over 55 tests cover the numerical core (FFT roundtrip and Parseval, spectral operators, analytical initial conditions, energy decay and dissipation rate) and the I/O layer (Parquet, HDF5 snapshots, end-to-end CLI).

## License

MIT
