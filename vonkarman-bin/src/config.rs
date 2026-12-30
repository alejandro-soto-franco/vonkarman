// Some fields are parsed but not yet used by the runner.
#![allow(dead_code)]

use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub struct ExperimentConfig {
    pub run: RunConfig,
    pub domain: DomainConfig,
    pub physics: PhysicsConfig,
    pub precision: Option<PrecisionConfig>,
    pub integrator: Option<IntegratorConfig>,
    pub initial_condition: IcConfig,
    pub commit_cycle: Option<CommitCycleConfig>,
    pub diagnostics: Option<DiagnosticsConfig>,
    pub termination: TerminationConfig,
}

#[derive(Debug, Deserialize)]
pub struct RunConfig {
    pub name: String,
    pub output_dir: String,
}

#[derive(Debug, Deserialize)]
pub struct DomainConfig {
    #[serde(rename = "type")]
    pub domain_type: String,
    /// Grid points per axis (cubic grid).
    pub n: usize,
    /// Domain length (default: 2*pi).
    #[serde(default = "default_domain_length")]
    pub l: f64,
    /// FFT backend: "auto" (default), "cufft", or "cpu".
    #[serde(default = "default_backend")]
    pub backend: String,
    /// Use the GPU-resident solver path (requires the `cuda` build feature).
    #[serde(default)]
    pub resident: bool,
}

fn default_backend() -> String {
    "auto".to_string()
}

fn default_domain_length() -> f64 {
    2.0 * std::f64::consts::PI
}

#[derive(Debug, Deserialize)]
pub struct PhysicsConfig {
    pub nu: f64,
}

#[derive(Debug, Deserialize)]
pub struct PrecisionConfig {
    #[serde(default = "default_precision")]
    pub tier: String,
}

fn default_precision() -> String {
    "f64".to_string()
}

#[derive(Debug, Deserialize)]
pub struct IntegratorConfig {
    #[serde(default = "default_method")]
    pub method: String,
    #[serde(default = "default_cfl_safety")]
    pub cfl_safety: f64,
}

fn default_method() -> String {
    "etd-rk4".to_string()
}

fn default_cfl_safety() -> f64 {
    0.5
}

#[derive(Debug, Deserialize)]
pub struct IcConfig {
    #[serde(rename = "type")]
    pub ic_type: String,
}

#[derive(Debug, Deserialize)]
pub struct CommitCycleConfig {
    #[serde(default = "default_one")]
    pub diagnostics_interval: u64,
    #[serde(default = "default_snapshot_interval")]
    pub snapshot_interval: u64,
    #[serde(default = "default_checkpoint_interval")]
    pub checkpoint_interval: u64,
}

fn default_one() -> u64 {
    1
}
fn default_snapshot_interval() -> u64 {
    1000
}
fn default_checkpoint_interval() -> u64 {
    5000
}

#[derive(Debug, Deserialize)]
pub struct DiagnosticsConfig {
    #[serde(default)]
    pub conservation_audit: bool,
    /// Emit the frame / coherence / pressure diagnostics CSV (Clifford-NS programme).
    #[serde(default)]
    pub frame_diagnostics: bool,
    /// Emit the vortex-line curvature diagnostics CSV: the eleven integral
    /// functionals, the near-null accounting and the affine rate split.
    #[serde(default)]
    pub curvature_diagnostics: bool,
    /// Steps between curvature diagnostics rows. Each row costs 45 inverse
    /// transforms, so it belongs at a coarser cadence than the scalar path, and
    /// fine enough that `d/dt` of every functional can be formed by differencing
    /// in time.
    #[serde(default = "default_curvature_interval")]
    pub curvature_interval: u64,
    /// Steps between evaluations of the affine split `d/dt G = E[G] + nu V[G]`.
    /// Four further evaluations of the functionals plus one dealiased nonlinear
    /// term, so several times the cost of a diagnostics row. Must be a multiple of
    /// `curvature_interval`, or the split lands on rows that are never written.
    #[serde(default = "default_curvature_rate_interval")]
    pub curvature_rate_interval: u64,
    /// Relative perturbation amplitude of the state-space central difference used
    /// for the split. `1e-5` balances `O(eps^2)` truncation against
    /// `O(1e-16/eps)` round-off.
    #[serde(default = "default_curvature_eps")]
    pub curvature_eps: f64,
    /// Steps between probe-integration evaluations of the viscous rate `V[G]`.
    /// Each costs `6 * curvature_probe_steps` solver steps, so this is the most
    /// expensive column in the file.
    #[serde(default = "default_curvature_probe_interval")]
    pub curvature_probe_interval: u64,
    /// Base span of each probe, in solver steps. The probe integrates twice that
    /// and Richardson-extrapolates, so the truncation is `O(span^2)`.
    #[serde(default = "default_curvature_probe_steps")]
    pub curvature_probe_steps: usize,
}

fn default_curvature_probe_interval() -> u64 {
    25
}
fn default_curvature_probe_steps() -> usize {
    1
}

fn default_curvature_interval() -> u64 {
    5
}
fn default_curvature_rate_interval() -> u64 {
    25
}
fn default_curvature_eps() -> f64 {
    1e-5
}

#[derive(Debug, Deserialize)]
pub struct TerminationConfig {
    pub max_steps: Option<u64>,
    pub max_time: Option<f64>,
    pub max_wall_hours: Option<f64>,
    pub max_vorticity_threshold: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_minimal_config() {
        let toml_str = r#"
[run]
name = "test-run"
output_dir = "./output/test"

[domain]
type = "periodic3d"
n = 64

[physics]
nu = 6.25e-4

[initial_condition]
type = "taylor-green"

[termination]
max_steps = 1000
"#;
        let cfg: ExperimentConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(cfg.run.name, "test-run");
        assert_eq!(cfg.domain.n, 64);
        assert!((cfg.physics.nu - 6.25e-4).abs() < 1e-10);
        assert_eq!(cfg.termination.max_steps, Some(1000));
    }

    #[test]
    fn parse_config_with_backend() {
        let toml_str = r#"
[run]
name = "test"
output_dir = "./output/test"

[domain]
type = "periodic3d"
n = 64
backend = "cufft"

[physics]
nu = 1e-3

[initial_condition]
type = "taylor-green"

[termination]
max_steps = 10
"#;
        let cfg: ExperimentConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(cfg.domain.backend, "cufft");
    }

    #[test]
    fn parse_config_default_backend() {
        let toml_str = r#"
[run]
name = "test"
output_dir = "./output/test"

[domain]
type = "periodic3d"
n = 64

[physics]
nu = 1e-3

[initial_condition]
type = "taylor-green"

[termination]
max_steps = 10
"#;
        let cfg: ExperimentConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(cfg.domain.backend, "auto");
    }

    #[test]
    fn parse_full_config() {
        let toml_str = r#"
[run]
name = "tg-re1600"
output_dir = "./output/tg-re1600"

[domain]
type = "periodic3d"
n = 384
l = 6.283185307179586

[physics]
nu = 6.25e-4

[precision]
tier = "f64"

[integrator]
method = "etd-rk4"
cfl_safety = 0.5

[initial_condition]
type = "taylor-green"

[commit_cycle]
diagnostics_interval = 1
snapshot_interval = 1000
checkpoint_interval = 5000

[diagnostics]
conservation_audit = true

[termination]
max_steps = 1_000_000
max_time = 10.0
max_wall_hours = 48.0
max_vorticity_threshold = 1e12
"#;
        let cfg: ExperimentConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(cfg.domain.n, 384);
        assert_eq!(cfg.integrator.as_ref().unwrap().method, "etd-rk4");
        assert_eq!(cfg.termination.max_steps, Some(1_000_000));
        assert!((cfg.termination.max_time.unwrap() - 10.0).abs() < 1e-14);
    }

    #[test]
    fn colliding_rings_configs_parse() {
        let manifest_dir = env!("CARGO_MANIFEST_DIR");
        for f in ["colliding_rings.toml", "colliding_rings_smoke.toml"] {
            let path = std::path::PathBuf::from(manifest_dir)
                .parent()
                .unwrap()
                .join("experiments")
                .join(f);
            let s = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("Failed to read {}: {}", path.display(), e));
            let _cfg: ExperimentConfig = toml::from_str(&s)
                .unwrap_or_else(|e| panic!("Failed to parse {}: {}", path.display(), e));
        }
    }
}
