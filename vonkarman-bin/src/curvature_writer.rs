//! CSV writer for the vortex-line curvature diagnostics and the affine rate split.
//!
//! Kept out of the Parquet scalar path for the same reason as the frame writer: this
//! is a research instrument for the 3D Navier-Stokes regularity programme, emitted
//! only when enabled, and a flat CSV keeps the post-processing trivial.
//!
//! Each row holds the per-step diagnostics, and, on the steps where they were
//! evaluated, two independent readings of the split:
//!
//! - `E_*` and `V_*`, from state-space central differences. Exact for a functional
//!   whose variational density is absolutely integrable, which `L32` is and `K` is
//!   not, so those columns are the RECORD of that obstruction rather than the
//!   measurement of `K`.
//! - `Vi_*`, the viscous rate from paired probe integrations at three viscosities,
//!   which never forms a variation and is what `V[K]` is read from.
//!
//! On the other steps those columns hold `nan`, so a reader can tell a missing
//! evaluation from a zero rate.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use vonkarman_diag::CurvatureDiagnostics;
use vonkarman_periodic::{CurvatureRates, ViscousProbe};

/// Streams curvature diagnostics rows to a CSV file.
pub struct CurvatureWriter {
    writer: BufWriter<File>,
}

/// Column names of the rate half of a row.
fn rate_header() -> String {
    let names = [
        "K", "A", "Bf", "Th", "Tw", "Mu1", "Mu2", "Ta", "Ch", "L32", "R",
    ];
    let mut cols: Vec<String> = Vec::with_capacity(24);
    for n in names.iter() {
        cols.push(format!("E_{n}"));
    }
    for n in names.iter() {
        cols.push(format!("V_{n}"));
    }
    cols.push("h_euler".to_string());
    cols.push("h_viscous".to_string());
    cols.join(",")
}

/// Column names of the probe-integration half of a row.
fn probe_header() -> String {
    let names = [
        "K", "A", "Bf", "Th", "Tw", "Mu1", "Mu2", "Ta", "Ch", "L32", "R",
    ];
    let mut cols: Vec<String> = names.iter().map(|n| format!("Vi_{n}")).collect();
    cols.push("probe_span".to_string());
    cols.push("probe_linearity".to_string());
    cols.push("probe_span_residual".to_string());
    cols.join(",")
}

impl CurvatureWriter {
    /// Create the file and write the header row.
    pub fn new(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        writeln!(
            writer,
            "{},{},{}",
            vonkarman_diag::curvature::csv_header(),
            rate_header(),
            probe_header()
        )?;
        writer.flush()?;
        Ok(Self { writer })
    }

    /// Append one row. `rates` and `probe` are `None` on the steps where each was
    /// skipped, which writes `nan` into the corresponding columns.
    pub fn write_row(
        &mut self,
        d: &CurvatureDiagnostics,
        rates: Option<&CurvatureRates>,
        probe: Option<&ViscousProbe>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let tail = match rates {
            Some(r) => {
                let e = r.euler.as_array();
                let v = r.viscous.as_array();
                let mut cols: Vec<String> = Vec::with_capacity(24);
                for x in e.iter().chain(v.iter()) {
                    cols.push(format!("{x:.9e}"));
                }
                cols.push(format!("{:.9e}", r.h_euler));
                cols.push(format!("{:.9e}", r.h_viscous));
                cols.join(",")
            }
            None => vec!["nan"; 24].join(","),
        };
        let ptail = match probe {
            Some(p) => {
                let mut cols: Vec<String> = p
                    .viscous
                    .as_array()
                    .iter()
                    .map(|x| format!("{x:.9e}"))
                    .collect();
                cols.push(format!("{:.9e}", p.span));
                cols.push(format!("{:.9e}", p.linearity_residual));
                cols.push(format!("{:.9e}", p.span_residual));
                cols.join(",")
            }
            None => vec!["nan"; 14].join(","),
        };
        writeln!(self.writer, "{},{},{}", d.csv_row(), tail, ptail)?;
        // Flushed per row. A row costs 45 inverse transforms and arrives at most
        // once a second, so buffering buys nothing, and an interrupted run would
        // otherwise lose everything the buffer still held.
        self.writer.flush()?;
        Ok(())
    }

    /// Flush and close.
    pub fn finish(mut self) -> Result<(), Box<dyn std::error::Error>> {
        self.writer.flush()?;
        Ok(())
    }
}
