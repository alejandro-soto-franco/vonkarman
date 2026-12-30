mod config;
mod curvature_writer;
mod diagnostics_writer;
mod frame_writer;
mod run;
#[cfg(feature = "cuda")]
mod run_resident;
mod validate;

use clap::{Parser, Subcommand};
use tracing_subscriber::fmt;
use vonkarman_bin::{curvature_analysis, export};

#[derive(Parser)]
#[command(
    name = "vonkarman",
    about = "Multi-precision pseudospectral Navier–Stokes solver"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run a simulation from a TOML config file.
    Run {
        /// Path to the experiment TOML config.
        #[arg(short, long)]
        config: String,
        /// FFT backend: auto, cufft, cpu. Overrides TOML config.
        #[arg(long, default_value = "")]
        backend: String,
        /// Path to a checkpoint file to restart from.
        #[arg(long)]
        restart: Option<String>,
    },
    /// Analyse a run's `curvature_diagnostics.csv`: monotonicity of K and R, the
    /// sign of the viscous part V[K], the best monotone combination of the
    /// reflection-even trio (K, A, Bf), and the near-null concentration of K.
    CurvatureFit {
        /// Path to a `curvature_diagnostics.csv`.
        #[arg(short, long)]
        input: String,
        /// A second run from the SAME initial condition at a different viscosity.
        /// Given one, `V[G]` is also read along the whole trajectory from the
        /// affine structure, which needs no variation at all.
        #[arg(long)]
        compare: Option<String>,
        /// Further runs to POOL into the monotone fit. A monotone functional has
        /// to decrease along every trajectory, so the pooled fit is the question
        /// and a per-run fit is only a necessary condition.
        #[arg(long, num_args = 1..)]
        pool: Vec<String>,
    },
    /// Convert a run's spectral checkpoints to a .vti/.pvd time series.
    ExportVtk {
        /// Directory containing checkpoint_*.h5 files.
        #[arg(short, long)]
        input: String,
        /// Output directory for frame_*.vti and series.pvd.
        #[arg(short, long)]
        output: String,
    },
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    fmt::init();

    let cli = Cli::parse();
    match cli.command {
        Commands::Run {
            config: config_path,
            backend,
            restart,
        } => {
            let contents = std::fs::read_to_string(&config_path)?;
            let mut config: config::ExperimentConfig = toml::from_str(&contents)?;
            if !backend.is_empty() {
                config.domain.backend = backend;
            }

            // Validate config before solver construction
            let errors = validate::validate_config(&config);
            if !errors.is_empty() {
                eprintln!("Configuration errors:");
                for e in &errors {
                    eprintln!("  - {e}");
                }
                std::process::exit(1);
            }

            run::run(&config, restart.as_deref())?;
        }
        Commands::CurvatureFit {
            input,
            compare,
            pool,
        } => {
            curvature_analysis::analyse(std::path::Path::new(&input))?;
            if let Some(other) = compare {
                println!();
                curvature_analysis::compare(
                    std::path::Path::new(&input),
                    std::path::Path::new(&other),
                )?;
            }
            if !pool.is_empty() {
                println!();
                let mut paths: Vec<&std::path::Path> = vec![std::path::Path::new(&input)];
                paths.extend(pool.iter().map(|p| std::path::Path::new(p.as_str())));
                curvature_analysis::pooled_fit(&paths)?;
            }
        }
        Commands::ExportVtk { input, output } => {
            export::export_vtk(&input, &output)?;
        }
    }

    Ok(())
}
