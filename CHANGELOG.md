# Changelog

## Unreleased

- Correct the canonical Taylor–Green sampling guidance: half-cell shifts can still collocate initial nulls on odd grids and grids congruent to 2 modulo 4. An eighth-cell shift avoids initial coordinate multiples of π/2, without guaranteeing finite clearance or absence of later nulls.
- Flag roundoff-scale sampled vorticity independently of its gradient ratio; degenerate nulls could otherwise pass the margin gate.
- Separate the short-time energy smoke test from exact projected nonlinear acceleration and ABC finite-time modal-decay witnesses.

## 0.3.1

### Spectral correction

- Correct odd-axis signed DFT frequencies and the padding/truncation index.
- Count an odd last R2C plane twice; only DC and an even Nyquist plane count once.
- Bound spectral shells by physical wavenumbers, not grid indices. Add modal viscous dissipation spectra while retaining the shell-center approximation.
- Pair conjugate phases in random initial conditions and omit even Nyquist planes; seed zero now selects a deterministic nonzero generator state. Seeded random fields change from previous releases.
- Add independent exact projection, Parseval, mixed-mode dealiased product, real-field energy and divergence tests. Qualification includes CPU Fourier and periodic solver tests, not a general regularity or GPU proof.

### Vorticity nulls on mesh points
- The unperturbed Taylor–Green datum places its vorticity nulls exactly on the mesh points of a uniform periodic grid with even `n`. Every diagnostic built from the vorticity direction field is singular at a null. At `32^3` the shipped `xi_energy` column reads `1.96e29` there against `5.55` for the same field sampled a half cell away, The value was quadrature artefact. `xi_energy_fd` moved from `4.85` to `5.08` over the same pair and looked sane.
- `ic::taylor_green_shifted` samples the field at `x_i = (i + shift) h`, in cells. `IcType::TaylorGreen` takes `shift`, default `0`. An existing config reproduces the canonical benchmark unchanged. The half-cell example cleared nulls at the reported 32³ resolution; see the newer guidance for odd and non-power-of-two grids.
- `FrameDiagnostics` reports `min_vorticity`, `null_cell_margin` (the distance in cells from the mesh point attaining `min |omega|` to the null it approaches) and `null_fraction` (the volume fraction under the floor at which `xi` is regularised). `null_is_collocated` reads the margin against `NULL_COLLOCATION_CELLS`. `FrameWriter` logs the condition once per run.
- The three columns are appended to the frame CSV and do not disturb a reader that maps by position. A test asserts the header and the row agree on column count.

### 2D bluff bodies
- `Spectral2D` covers an `nx x ny` grid over `[0, lx) x [0, ly)` in place of a square `n x n` box over `[0, 2 pi)^2`. Wavenumbers are physical and the 2/3 dealias mask stays in mode-index space. `Spectral2D::new_square` preserves the old constructor.
- `Penalisation`: Brinkman volume penalisation of a stationary circular cylinder with a `tanh`-smoothed mask. The exact exponential substep sits in a Strang split around IF-RK4 and makes the penalisation parameter independent of the step size. A spectral curl reforms the vorticity and doubles as the Helmholtz projection.
- A downstream fringe relaxes vorticity to zero so that the wake does not re-enter the periodic box as inflow.
- `Sim::set_mean_flow` sets a uniform stream. The solver keeps the vorticity-free stream outside the state and adds it where it acts: advection, the penalisation substep (where the mask gradient crossed with the stream is what generates vorticity at the body), `Sim::total_velocity` and `Sim::streamfunction`.
- `Sim::streamfunction` returns the Poisson solve plus the analytic `u_mean * y` mean part.
- `.npy` frame export (`psi`, `omega`, `speed`, `mask`) with a `meta.json` sidecar. A `cylinder` driver binary takes a TOML config.
- Validation against published benchmarks: `C_d` and recirculation length at Re 40, Strouhal number at Re 100, both ignored by default.
- Fixed an index transposition in `write_dye_png` that a square grid masked.
- `cylinder` checkpoints and resumes an interrupted long run. Three changes affect any reader of a run's output directory:
  - `meta.json` has a new boolean `complete` key. It is `false` from the start of the run until the process reaches its own configured step count, then `true`. A reader that builds a fixed-field record from `meta.json` raises a type error on the new key and needs the field added.
  - While `complete` is `false`, `frames` is the planned count and an interrupted run can leave fewer `.npy` files than `frames` states. Read the files present in the directory until `complete` is `true`.
  - A `checkpoint.bin` file may appear in the output directory. It is solver state for resuming and nothing downstream needs to read it. Delete it after the intended run has finished. A checkpoint-and-resume split writes `complete: true` at the end of its first half too, and deleting `checkpoint.bin` then discards the state the second half needs.

### Resident GPU memory
- ETD-RK4 stage fold: the resident solver uses three spectral stage triples in place of four. It folds `n23 = n2 + n3` in place after the stage-4 combination and reuses the freed buffer for `n4`. Two new `#[cuda_module]` kernels (`cplx_add_assign`, a bit-identical `add.f64`, and `etd_final_folded`) are regenerated into the checked-in PTX via `cargo oxide build`. The folded final matches the CPU FMA reference at the tolerance of the four-buffer `etd_final`, and differs bitwise from the GPU `etd_final` kernel because the backend regroups sub-ULP. The full resident step matches the CPU solver to 1.52e-15. Buffer-only footprint drops ~387 MiB at 256^3 (6.420 to 6.042 GiB) and ~48 MiB at 128^3.

## 0.2.0 (2026-04-11)

### cuFFT GPU backend
- `CufftBackend`: runtime-loaded cuFFT/CUDA via `libloading` (no compile-time CUDA dependency)
- `BackendMode` (Auto/Cufft/Cpu) with `create_backend` factory and auto-fallback
- `Periodic3D` refactored to `Box<dyn FftBackend<f64>>` for backend polymorphism
- `--backend` CLI flag and TOML `backend` config field

### Operational guarantees
- Checkpoint write/read (HDF5) with bitwise-exact roundtrip
- `Periodic3D::from_checkpoint` constructor for exact solver restart
- `--restart` CLI flag for checkpoint restart
- SIGINT/SIGTERM graceful shutdown with emergency checkpoint
- Input config validation (power-of-2 grid, nu>0, termination, backend, CFL)
- Periodic checkpoint writing at configurable intervals

### Conservation monitoring
- `AuditConfig` with configurable tolerances for the energy budget, divergence-free and Parseval identity checks
- `halt_on_violation` option for strict mode
- TOML-configurable tolerance fields

### Precision tests
- Spectral convergence (Taylor–Green N=8..64, energy error < 5e-4)
- Parseval identity verification (residual < 1e-12 at N=8,16,32)
- Energy budget closure (midpoint enstrophy, 100% steps within tolerance)
- Helicity conservation (ABC flow viscous decay)
- Checkpoint-restart bitwise identity
- Reference data validation (Taylor–Green Re=1600 N=128 vs Brachet 1983, ignored/long-running)

### Benchmark infrastructure
- Cross-solver comparison: hit3d (Fortran), spectralDNS (Python), Dedalus (Python), TurboGenPY (Python)
- `run_all.py` orchestrator with build/run/compare/report subcommands
- Digitised Brachet 1983 and van Rees 2011 reference data
- Matplotlib figure generation (energy, enstrophy, dissipation, performance)

## 0.1.0 (2026-04-06)

### Core solver

- Cargo workspace with 6 crates (`core`, `fft`, `periodic`, `diag`, `io`, `bin`)
- `Float` trait with f64 implementation (multi-precision ready)
- Complex number utilities, Kahan-compensated summation
- `GridSpec`, `ScalarField`, `VectorField` field types
- `SpectralOps`: wavenumber arrays, spectral curl, Leray projection, viscous operator
- `Domain` trait and `PhysicsParams` for solver abstraction
- `FftBackend` trait with pure-Rust ndrustfft CPU backend
- Dealiased cross product via 3/2 zero-padding
- ETD-RK4 time integrator with Kassam–Trefethen contour integral phi-functions
- Taylor–Green vortex initial condition
- Nonlinear term in rotation form (spectral curl + dealiased cross + Leray)
- `Periodic3D` solver with adaptive CFL timestepping
- Scalar diagnostics (energy, enstrophy, helicity, superhelicity, max vorticity)
- Conservation audit (energy monotonicity, NaN detection)
- TOML experiment configuration parsing
- Parquet diagnostics time series writer (Arrow + ZSTD compression)
- `vonkarman run` CLI subcommand with termination conditions
- Integration tests: energy decay, exponential short-time agreement, CLI end-to-end

### Extended initial conditions and diagnostics

- Shell-averaged energy spectrum E(k) with compensated and dissipation spectra
- ABC/Beltrami flow IC (eigenfunction of curl, helicity conservation test)
- Anti-parallel vortex tubes IC (Kerr/Hou–Li reconnection geometry)
- Kida–Pelz high-symmetry IC (octahedral group, depletion studies)
- Random isotropic turbulence IC (von Karman spectrum, Leray-projected, seeded RNG)
- Classical RK4 integrator (cross-validation against ETD-RK4)
- `vonkarman-io` crate with HDF5 snapshot writer/reader (velocity, vorticity, spectral state, metadata)
