use crate::config::ExperimentConfig;
use crate::curvature_writer::CurvatureWriter;
use crate::diagnostics_writer::DiagnosticsWriter;
use crate::frame_writer::FrameWriter;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use tracing::{info, warn};
use vonkarman_core::domain::Domain;
use vonkarman_core::field::GridSpec;
use vonkarman_diag::audit::ConservationAudit;
use vonkarman_diag::scalar::ScalarDiagnostics;
use vonkarman_fft::BackendMode;
use vonkarman_io::write_checkpoint;
use vonkarman_periodic::{IcType, Periodic3D};

/// Dispatch to the GPU-resident run path (compiled only with `--features cuda`).
fn run_resident_dispatch(config: &ExperimentConfig) -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(feature = "cuda")]
    {
        crate::run_resident::run_resident(config)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = config;
        Err(
            "resident GPU path ([domain] resident = true) requires building with \
             --features cuda (nightly toolchain + CUDA toolkit)"
                .into(),
        )
    }
}

pub fn run(
    config: &ExperimentConfig,
    restart: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    if config.domain.resident {
        return run_resident_dispatch(config);
    }
    let grid = GridSpec::cubic(config.domain.n, config.domain.l);
    let nu = config.physics.nu;

    info!(
        name = %config.run.name,
        n = config.domain.n,
        nu = nu,
        re = 1.0 / nu,
        "starting simulation"
    );

    let backend_mode = BackendMode::from_str_loose(&config.domain.backend);

    let mut solver = if let Some(restart_path) = restart {
        info!(path = restart_path, "restarting from checkpoint");
        let data = vonkarman_io::read_checkpoint(Path::new(restart_path))?;
        Periodic3D::from_checkpoint(data, backend_mode)
    } else {
        // Parse IC type
        let ic = match config.initial_condition.ic_type.as_str() {
            "taylor-green" => IcType::TaylorGreen { shift: 0.0 },
            "anti-parallel-tubes" | "anti-parallel" => IcType::AntiParallelTubes {
                circulation: 1.0,
                core_radius: 0.3,
                separation: 1.0,
                perturbation: 0.1,
            },
            "abc" | "beltrami" => IcType::Abc {
                a: 1.0,
                b: 1.0,
                c: 1.0,
            },
            "kida-pelz" => IcType::KidaPelz,
            "random-isotropic" | "random" => IcType::RandomIsotropic {
                k_peak: 4.0,
                energy: 0.5,
                seed: 42,
            },
            "colliding-vortex-rings" | "colliding-rings" => IcType::CollidingVortexRings {
                // Defaults mirror ic/mod.rs: default_ring_radius=1.0, default_ring_core_radius=0.35,
                // default_one=1.0 (circulation), default_ring_separation=2.0, default_ring_axis=2.
                // Those helpers are crate-private in vonkarman-periodic so literals are used here.
                ring_radius: 1.0,
                core_radius: 0.35,
                circulation: 1.0,
                separation: 2.0,
                axis: 2,
            },
            other => return Err(format!("unknown IC type: {other}").into()),
        };
        Periodic3D::new(grid, nu, ic, backend_mode)
    };

    // Set up output
    let output_dir = Path::new(&config.run.output_dir);
    std::fs::create_dir_all(output_dir)?;
    let parquet_path = output_dir.join("diagnostics.parquet");
    let mut writer = DiagnosticsWriter::new(&parquet_path)?;

    let diag_interval = config
        .commit_cycle
        .as_ref()
        .map(|c| c.diagnostics_interval)
        .unwrap_or(1);

    let audit_enabled = config
        .diagnostics
        .as_ref()
        .map(|d| d.conservation_audit)
        .unwrap_or(true);
    let mut audit = ConservationAudit::new();

    let frame_enabled = config
        .diagnostics
        .as_ref()
        .map(|d| d.frame_diagnostics)
        .unwrap_or(false);
    let mut frame_writer = if frame_enabled {
        let p = output_dir.join("frame_diagnostics.csv");
        info!(path = %p.display(), "frame diagnostics enabled");
        Some(FrameWriter::new(&p)?)
    } else {
        None
    };

    let curv_enabled = config
        .diagnostics
        .as_ref()
        .map(|d| d.curvature_diagnostics)
        .unwrap_or(false);
    let curv_interval = config
        .diagnostics
        .as_ref()
        .map(|d| d.curvature_interval)
        .unwrap_or(5)
        .max(1);
    let curv_rate_interval = config
        .diagnostics
        .as_ref()
        .map(|d| d.curvature_rate_interval)
        .unwrap_or(25)
        .max(1);
    let curv_eps = config
        .diagnostics
        .as_ref()
        .map(|d| d.curvature_eps)
        .unwrap_or(1e-5);
    let curv_probe_interval = config
        .diagnostics
        .as_ref()
        .map(|d| d.curvature_probe_interval)
        .unwrap_or(25)
        .max(1);
    let curv_probe_steps = config
        .diagnostics
        .as_ref()
        .map(|d| d.curvature_probe_steps)
        .unwrap_or(1)
        .max(1);
    let mut curv_writer = if curv_enabled {
        let p = output_dir.join("curvature_diagnostics.csv");
        info!(
            path = %p.display(),
            interval = curv_interval,
            rate_interval = curv_rate_interval,
            probe_interval = curv_probe_interval,
            probe_steps = curv_probe_steps,
            eps = curv_eps,
            "curvature diagnostics enabled"
        );
        Some(CurvatureWriter::new(&p)?)
    } else {
        None
    };

    let max_steps = config.termination.max_steps.unwrap_or(u64::MAX);
    let max_time = config.termination.max_time.unwrap_or(f64::INFINITY);
    let max_wall_hours = config.termination.max_wall_hours.unwrap_or(f64::INFINITY);
    let max_vort = config
        .termination
        .max_vorticity_threshold
        .unwrap_or(f64::INFINITY);

    let wall_start = Instant::now();

    // Signal handling: graceful shutdown on SIGINT/SIGTERM
    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_clone = shutdown.clone();
    ctrlc::set_handler(move || {
        if shutdown_clone.load(Ordering::Relaxed) {
            // Second signal: force exit
            eprintln!("\nForced exit (second signal)");
            std::process::exit(1);
        }
        shutdown_clone.store(true, Ordering::Relaxed);
        eprintln!("\nShutdown requested, finishing current step...");
    })
    .expect("failed to set signal handler");

    // Write initial diagnostics
    let diag = ScalarDiagnostics::from_domain(&solver);
    writer.write_row(&diag)?;
    if let Some(fw) = frame_writer.as_mut() {
        fw.write_row(&solver.frame_diagnostics())?;
    }
    if curv_writer.is_some() {
        let cd = solver.curvature_diagnostics();
        let cr = solver.curvature_rates(curv_eps);
        let cp = solver.curvature_viscous_rate(curv_probe_steps);
        info!(
            k = cd.f.k,
            r = cd.f.r,
            v_k_probe = cp.viscous.k,
            v_k_state = cr.viscous.k,
            probe_linearity = cp.linearity_residual,
            div_residual = cd.div_residual,
            tail_frac_d3 = cd.tail_frac_d3,
            "initial curvature diagnostics"
        );
        if let Some(cw) = curv_writer.as_mut() {
            cw.write_row(&cd, Some(&cr), Some(&cp))?;
        }
    }
    info!(
        step = 0,
        energy = diag.energy,
        enstrophy = diag.enstrophy,
        max_vorticity = diag.max_vorticity,
        "initial state"
    );

    let checkpoint_interval = config
        .commit_cycle
        .as_ref()
        .map(|c| c.checkpoint_interval)
        .unwrap_or(0);

    // Main simulation loop
    loop {
        solver.step();
        let step = solver.step_count();
        let time = solver.time();

        // Diagnostics
        if step % diag_interval == 0 {
            let diag = ScalarDiagnostics::from_domain(&solver);
            writer.write_row(&diag)?;

            if audit_enabled {
                audit.check_diagnostics(&diag, nu);
            }

            if let Some(fw) = frame_writer.as_mut() {
                fw.write_row(&solver.frame_diagnostics())?;
            }

            if step.is_multiple_of(100) {
                info!(
                    step = step,
                    time = time,
                    dt = solver.dt(),
                    energy = diag.energy,
                    enstrophy = diag.enstrophy,
                    max_vorticity = diag.max_vorticity,
                    "progress"
                );
            }
        }

        // Curvature diagnostics, on their own cadence: 45 inverse transforms a row,
        // and several times that on the steps where the affine split is evaluated.
        if curv_writer.is_some() && step.is_multiple_of(curv_interval) {
            let cd = solver.curvature_diagnostics();
            let cr = if step.is_multiple_of(curv_rate_interval) {
                Some(solver.curvature_rates(curv_eps))
            } else {
                None
            };
            let cp = if step.is_multiple_of(curv_probe_interval) {
                Some(solver.curvature_viscous_rate(curv_probe_steps))
            } else {
                None
            };
            if let Some(cw) = curv_writer.as_mut() {
                cw.write_row(&cd, cr.as_ref(), cp.as_ref())?;
            }
        }

        // Periodic checkpoints
        if checkpoint_interval > 0 && step % checkpoint_interval == 0 {
            let cp_path = output_dir.join(format!("checkpoint_{step:08}.h5"));
            let cp_data = solver.checkpoint_data();
            if let Err(e) = write_checkpoint(&cp_path, &cp_data) {
                warn!(?e, "failed to write checkpoint");
            } else {
                info!(step = step, path = %cp_path.display(), "checkpoint written");
            }
        }

        // Termination checks
        if step >= max_steps {
            info!(step = step, "reached max_steps");
            break;
        }
        if time >= max_time {
            info!(time = time, "reached max_time");
            break;
        }
        let wall_hours = wall_start.elapsed().as_secs_f64() / 3600.0;
        if wall_hours >= max_wall_hours {
            info!(wall_hours = wall_hours, "reached max_wall_hours");
            break;
        }
        if solver.max_vorticity() >= max_vort {
            warn!(
                max_vorticity = solver.max_vorticity(),
                "vorticity threshold exceeded"
            );
            break;
        }
        if solver.energy().is_nan() {
            warn!("NaN detected in energy, aborting");
            break;
        }

        // Signal shutdown
        if shutdown.load(Ordering::Relaxed) {
            info!("signal received, writing final checkpoint");
            let cp_path = output_dir.join("emergency_checkpoint.h5");
            let cp_data = solver.checkpoint_data();
            if let Err(e) = write_checkpoint(&cp_path, &cp_data) {
                warn!(?e, "failed to write emergency checkpoint");
            }
            info!(path = %cp_path.display(), "emergency checkpoint written");
            break;
        }
    }

    // Finalize
    writer.finish()?;
    if let Some(fw) = frame_writer {
        fw.finish()?;
    }
    if let Some(cw) = curv_writer {
        cw.finish()?;
    }

    if audit.has_violations() {
        warn!(
            count = audit.violations.len(),
            "conservation violations detected"
        );
        for v in &audit.violations {
            warn!(?v, "violation");
        }
    }

    info!(
        steps = solver.step_count(),
        time = solver.time(),
        wall_secs = wall_start.elapsed().as_secs_f64(),
        "simulation complete"
    );

    Ok(())
}
