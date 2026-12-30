//! Post-processing of a `curvature_diagnostics.csv` time series.
//!
//! Four questions, answered from the series rather than from an ensemble:
//!
//! 1. Is `K` monotone along the trajectory, and is `R` monotone? Over what
//!    fraction of the trajectory does each decrease, and does the sign of the
//!    change track the enstrophy production?
//! 2. What is the sign of the viscous part `V[K]`, and does the affine split
//!    `d/dt G = E[G] + nu V[G]` reproduce the time-differenced derivative?
//! 3. Does any linear combination `c1 K + c2 A + c3 Bf` decrease monotonically?
//!    These three are the reflection-even members of the family and the only ones
//!    that can be strictly monotone over a reflection-closed class.
//! 4. How much of `K` comes from the near-null region?
//!
//! Time derivatives come from centred differences on a NON-UNIFORM time grid, since
//! the timestep is set by the CFL condition and moves. The truncation error of the
//! non-uniform three-point rule is `O(h_- h_+)` times the third derivative, and the
//! reported `dt_span` is what sets it.

use std::collections::HashMap;
use std::path::Path;

/// One parsed time series, column-major.
pub struct Series {
    /// Column name to values.
    pub cols: HashMap<String, Vec<f64>>,
    /// Number of rows.
    pub n: usize,
}

impl Series {
    /// Parse a curvature diagnostics CSV. Non-finite entries are kept as they are,
    /// so a missing rate evaluation stays visible as a NaN rather than as a zero.
    pub fn read(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let text = std::fs::read_to_string(path)?;
        let mut lines = text.lines();
        let header: Vec<String> = lines
            .next()
            .ok_or("empty csv")?
            .split(',')
            .map(|s| s.trim().to_string())
            .collect();
        let mut cols: HashMap<String, Vec<f64>> = header
            .iter()
            .map(|h| (h.clone(), Vec::<f64>::new()))
            .collect();
        let mut n = 0usize;
        for line in lines {
            if line.trim().is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.split(',').collect();
            if parts.len() != header.len() {
                continue;
            }
            for (h, p) in header.iter().zip(parts.iter()) {
                let v = p.trim().parse::<f64>().unwrap_or(f64::NAN);
                cols.get_mut(h).expect("header key").push(v);
            }
            n += 1;
        }
        Ok(Series { cols, n })
    }

    /// A column by name, or an error naming it.
    pub fn col(&self, name: &str) -> Result<&[f64], String> {
        self.cols
            .get(name)
            .map(|v| v.as_slice())
            .ok_or_else(|| format!("column {name} is absent"))
    }
}

/// Centred difference on a non-uniform grid, one-sided at the ends.
///
/// With `h_- = t_i - t_{i-1}` and `h_+ = t_{i+1} - t_i` the three-point rule is
/// exact on quadratics and has truncation `O(h_- h_+ f''')`, which is what the
/// reported timestep span bounds.
pub fn ddt(t: &[f64], f: &[f64]) -> Vec<f64> {
    let n = t.len();
    let mut d = vec![f64::NAN; n];
    if n < 3 {
        return d;
    }
    for i in 1..n - 1 {
        let hm = t[i] - t[i - 1];
        let hp = t[i + 1] - t[i];
        if hm <= 0.0 || hp <= 0.0 {
            continue;
        }
        // f'(t_i) = -h_+/(h_-(h_-+h_+)) f_{i-1} + (h_+-h_-)/(h_- h_+) f_i
        //           + h_-/(h_+(h_-+h_+)) f_{i+1},
        // written over the common denominator h_- h_+ (h_- + h_+). The SHORT interval
        // weights the FAR sample: swapping hm and hp here leaves the rule exact on
        // linears and wrong on quadratics, which the unit test rejects.
        d[i] = (hm * hm * f[i + 1] - hp * hp * f[i - 1] + (hp * hp - hm * hm) * f[i])
            / (hm * hp * (hm + hp));
    }
    d[0] = (f[1] - f[0]) / (t[1] - t[0]);
    d[n - 1] = (f[n - 1] - f[n - 2]) / (t[n - 1] - t[n - 2]);
    d
}

/// Time-weighted fraction of the trajectory over which `d` is negative.
fn decreasing_fraction(t: &[f64], d: &[f64]) -> f64 {
    let mut down = 0.0;
    let mut total = 0.0;
    for i in 1..t.len() - 1 {
        if !d[i].is_finite() {
            continue;
        }
        let w = 0.5 * (t[i + 1] - t[i - 1]);
        total += w;
        if d[i] < 0.0 {
            down += w;
        }
    }
    if total > 0.0 { down / total } else { f64::NAN }
}

/// Pearson correlation over the finite entries the two series share.
fn correlation(a: &[f64], b: &[f64]) -> f64 {
    let pairs: Vec<(f64, f64)> = a
        .iter()
        .zip(b.iter())
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .map(|(x, y)| (*x, *y))
        .collect();
    let n = pairs.len() as f64;
    if n < 3.0 {
        return f64::NAN;
    }
    let ma = pairs.iter().map(|p| p.0).sum::<f64>() / n;
    let mb = pairs.iter().map(|p| p.1).sum::<f64>() / n;
    let mut sab = 0.0;
    let mut saa = 0.0;
    let mut sbb = 0.0;
    for (x, y) in pairs.iter() {
        sab += (x - ma) * (y - mb);
        saa += (x - ma) * (x - ma);
        sbb += (y - mb) * (y - mb);
    }
    if saa <= 0.0 || sbb <= 0.0 {
        return f64::NAN;
    }
    sab / (saa * sbb).sqrt()
}

/// Best monotone combination of three series, and its residual.
///
/// Seeks a unit vector `c` on `S^2` minimising `max_t (M c)_t`, with the rows of
/// `M` scaled to unit Euclidean norm so the residual is comparable across time. A
/// negative residual means the combination `c` decreases at every recorded time; a
/// positive one is the smallest violation any combination has to accept, in units
/// of the row norm. The search is a dense sweep of the sphere followed by three
/// rounds of local refinement, which for a three-dimensional feasibility question is
/// exact enough to decide the sign and is free of any solver dependency.
pub struct Combination {
    /// Coefficients, unit norm.
    pub c: [f64; 3],
    /// `min_c max_t (M c)_t`, in units of the row norm.
    pub residual: f64,
}

/// Fit the best monotone combination. `rows` holds `(dK/dt, dA/dt, dBf/dt)` per time.
pub fn best_monotone_combination(rows: &[[f64; 3]]) -> Combination {
    let normed: Vec<[f64; 3]> = rows
        .iter()
        .filter(|r| r.iter().all(|x| x.is_finite()))
        .map(|r| {
            let n = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt().max(1e-300);
            [r[0] / n, r[1] / n, r[2] / n]
        })
        .collect();
    let worst = |c: [f64; 3]| -> f64 {
        normed
            .iter()
            .map(|r| r[0] * c[0] + r[1] * c[1] + r[2] * c[2])
            .fold(f64::NEG_INFINITY, f64::max)
    };
    // Fibonacci sweep of the sphere, then refine.
    let mut best = ([1.0, 0.0, 0.0], f64::INFINITY);
    let n = 200_000usize;
    let golden = (1.0 + 5.0_f64.sqrt()) / 2.0;
    for i in 0..n {
        let mu = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
        let s = (1.0 - mu * mu).max(0.0).sqrt();
        let ph = 2.0 * std::f64::consts::PI * i as f64 / golden;
        let c = [s * ph.cos(), s * ph.sin(), mu];
        let w = worst(c);
        if w < best.1 {
            best = (c, w);
        }
    }
    let mut radius = 0.05;
    for _ in 0..4 {
        let mut improved = best;
        for a in -12..=12 {
            for b in -12..=12 {
                let da = radius * a as f64 / 12.0;
                let db = radius * b as f64 / 12.0;
                // Perturb in the tangent plane, then renormalise.
                let e1 = if best.0[2].abs() < 0.9 {
                    let t = [-best.0[1], best.0[0], 0.0];
                    let n = (t[0] * t[0] + t[1] * t[1]).sqrt();
                    [t[0] / n, t[1] / n, 0.0]
                } else {
                    [1.0, 0.0, 0.0]
                };
                let e2 = [
                    best.0[1] * e1[2] - best.0[2] * e1[1],
                    best.0[2] * e1[0] - best.0[0] * e1[2],
                    best.0[0] * e1[1] - best.0[1] * e1[0],
                ];
                let mut c = [
                    best.0[0] + da * e1[0] + db * e2[0],
                    best.0[1] + da * e1[1] + db * e2[1],
                    best.0[2] + da * e1[2] + db * e2[2],
                ];
                let n = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
                for v in c.iter_mut() {
                    *v /= n;
                }
                let w = worst(c);
                if w < improved.1 {
                    improved = (c, w);
                }
            }
        }
        best = improved;
        radius *= 0.25;
    }
    Combination {
        c: best.0,
        residual: best.1,
    }
}

/// Rows `(dK/dt, dA/dt, dBf/dt)` of one run, for the pooled fit.
pub fn even_trio_rates(path: &Path) -> Result<Vec<[f64; 3]>, Box<dyn std::error::Error>> {
    let s = Series::read(path)?;
    let t = s.col("time")?.to_vec();
    let dk = ddt(&t, s.col("K")?);
    let da = ddt(&t, s.col("A")?);
    let dbf = ddt(&t, s.col("Bf")?);
    // Endpoints use a one-sided difference; leave them out of a feasibility question.
    Ok((1..s.n.saturating_sub(1))
        .map(|i| [dk[i], da[i], dbf[i]])
        .collect())
}

/// Best monotone combination of `(K, A, Bf)` over the POOLED rows of several runs.
///
/// A monotone functional has to decrease along EVERY trajectory, so pooling is the
/// question the programme asks and a per-run fit is only a necessary condition. The
/// three are the reflection-even members of the family and the only ones that can be
/// strictly monotone over a reflection-closed class.
pub fn pooled_fit(paths: &[&Path]) -> Result<(), Box<dyn std::error::Error>> {
    println!("== pooled monotone fit over {} runs ==", paths.len());
    let mut all: Vec<[f64; 3]> = Vec::new();
    for p in paths.iter() {
        let rows = even_trio_rates(p)?;
        let c = best_monotone_combination(&rows);
        println!(
            "  {}: {} rows, best on its own c = ({:+.4}, {:+.4}, {:+.4}), residual {:+.4e}",
            p.display(),
            rows.len(),
            c.c[0],
            c.c[1],
            c.c[2],
            c.residual
        );
        all.extend(rows);
    }
    let c = best_monotone_combination(&all);
    println!(
        "  POOLED over {} rows: c = ({:+.6}, {:+.6}, {:+.6}), residual {:+.6e}",
        all.len(),
        c.c[0],
        c.c[1],
        c.c[2],
        c.residual
    );
    println!(
        "  {}",
        if c.residual < 0.0 {
            "one combination decreases along every trajectory at every recorded time"
        } else {
            "NO combination decreases along every trajectory: the smallest violation \
any of them has to accept is the residual above, in units of the row norm"
        }
    );
    Ok(())
}

/// Run the whole analysis on one CSV and print the report.
pub fn analyse(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let s = Series::read(path)?;
    if s.n < 5 {
        return Err(format!("{} holds only {} rows", path.display(), s.n).into());
    }
    let t = s.col("time")?.to_vec();
    let nu = s.col("nu")?[0];
    println!("== {} ==", path.display());
    println!(
        "rows {}, time {:.4} to {:.4}, nu {:.4e}",
        s.n,
        t[0],
        t[s.n - 1],
        nu
    );
    let mut dtmin = f64::INFINITY;
    let mut dtmax: f64 = 0.0;
    for i in 1..s.n {
        let h = t[i] - t[i - 1];
        dtmin = dtmin.min(h);
        dtmax = dtmax.max(h);
    }
    println!("sampling interval {dtmin:.5e} to {dtmax:.5e}");

    let k = s.col("K")?.to_vec();
    let r = s.col("R")?.to_vec();
    let a = s.col("A")?.to_vec();
    let bf = s.col("Bf")?.to_vec();
    let prod = s.col("production")?.to_vec();
    let dk = ddt(&t, &k);
    let dr = ddt(&t, &r);
    let da = ddt(&t, &a);
    let dbf = ddt(&t, &bf);

    // Truncation of the centred difference, measured rather than asserted: recompute
    // it on every second sample, which doubles h, and take a third of the gap. For an
    // O(h^2) rule that is the leading term of the finer estimate.
    let trunc = |f: &[f64]| -> f64 {
        let d1 = ddt(&t, f);
        let ts: Vec<f64> = t.iter().step_by(2).cloned().collect();
        let fs: Vec<f64> = f.iter().step_by(2).cloned().collect();
        let d2 = ddt(&ts, &fs);
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for (j, dj) in d2
            .iter()
            .enumerate()
            .take(d2.len().saturating_sub(1))
            .skip(1)
        {
            let i = 2 * j;
            if i >= d1.len() || !d1[i].is_finite() || !dj.is_finite() {
                continue;
            }
            worst = worst.max((d1[i] - dj).abs() / 3.0);
            scale = scale.max(d1[i].abs());
        }
        if scale > 0.0 { worst / scale } else { f64::NAN }
    };

    println!("\n-- 1. monotonicity");
    for (nm, v, d) in [("K", &k, &dk), ("R", &r, &dr)] {
        let frac = decreasing_fraction(&t, d);
        let corr = correlation(d, &prod);
        println!(
            "  {nm}: start {:.6e} end {:.6e} min {:.6e} max {:.6e}",
            v[0],
            v[s.n - 1],
            v.iter().cloned().fold(f64::INFINITY, f64::min),
            v.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        );
        println!(
            "     decreasing over {:.4} of the trajectory; corr(d{nm}/dt, production) = {corr:+.4}",
            frac
        );
        println!(
            "     centred-difference truncation, relative to the peak rate: {:.2e}",
            trunc(v)
        );
    }

    println!("\n-- 2. the affine split");
    // The measurement is `Vi_K`, from paired probe integrations at three
    // viscosities. `E[K]` follows from the time-differenced `dK/dt` and the
    // identity, so the Euler part costs nothing extra.
    if let Ok(vi) = s.col("Vi_K") {
        let mut neg = 0usize;
        let mut tot = 0usize;
        let mut vmin = f64::INFINITY;
        let mut vmax = f64::NEG_INFINITY;
        for i in 0..s.n {
            if !vi[i].is_finite() {
                continue;
            }
            tot += 1;
            if vi[i] < 0.0 {
                neg += 1;
            }
            vmin = vmin.min(vi[i]);
            vmax = vmax.max(vi[i]);
        }
        println!("  V[K] by probe integration: {tot} evaluations, negative at {neg}");
        println!("  V[K] range [{vmin:.6e}, {vmax:.6e}]");
        for nm in ["probe_linearity", "probe_span_residual"] {
            let v = s.col(nm)?;
            let fin: Vec<f64> = v.iter().cloned().filter(|x| x.is_finite()).collect();
            if !fin.is_empty() {
                println!(
                    "  {nm:>20}: mean {:.3e}  max {:.3e}",
                    fin.iter().sum::<f64>() / fin.len() as f64,
                    fin.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
                );
            }
        }
        // E[K] = dK/dt - nu V[K], and its sign says whether the Euler part is the
        // one driving K up.
        let mut epos = 0usize;
        let mut etot = 0usize;
        let mut emin = f64::INFINITY;
        let mut emax = f64::NEG_INFINITY;
        for i in 1..s.n - 1 {
            if !(vi[i].is_finite() && dk[i].is_finite()) {
                continue;
            }
            let e = dk[i] - nu * vi[i];
            etot += 1;
            if e > 0.0 {
                epos += 1;
            }
            emin = emin.min(e);
            emax = emax.max(e);
        }
        if etot > 0 {
            println!("  E[K] = dK/dt - nu V[K]: {etot} values, positive at {epos}");
            println!("  E[K] range [{emin:.6e}, {emax:.6e}]");
        } else {
            println!("  E[K]: no probe row sits at an interior time, so none is formed");
        }
        // Every probe row, so the sign is readable rather than summarised.
        let prod_col = s.col("production")?;
        let vir = s.col("Vi_R").unwrap_or(&[]);
        let lin = s.col("probe_linearity").unwrap_or(&[]);
        println!(
            "  {:>9} {:>13} {:>13} {:>13} {:>13} {:>10}",
            "time", "V[K]", "nu V[K]", "E[K]", "V[R]", "linearity"
        );
        for i in 0..s.n {
            if !vi[i].is_finite() {
                continue;
            }
            let e = if i > 0 && i + 1 < s.n && dk[i].is_finite() {
                dk[i] - nu * vi[i]
            } else {
                f64::NAN
            };
            println!(
                "  {:9.4} {:+13.5e} {:+13.5e} {:+13.5e} {:+13.5e} {:10.2e}",
                t[i],
                vi[i],
                nu * vi[i],
                e,
                vir.get(i).copied().unwrap_or(f64::NAN),
                lin.get(i).copied().unwrap_or(f64::NAN)
            );
        }
        let _ = prod_col;
        // Same for R, whose scale invariance is what would transfer a bound.
        if let Ok(vir) = s.col("Vi_R") {
            let mut rneg = 0usize;
            let mut rtot = 0usize;
            for i in 0..s.n {
                if vir[i].is_finite() {
                    rtot += 1;
                    if vir[i] < 0.0 {
                        rneg += 1;
                    }
                }
            }
            println!("  V[R] by probe integration: {rtot} evaluations, negative at {rneg}");
        }
    }
    // The state-space split, kept as the record of the equi-integrability
    // obstruction. It is exact for L32, whose variational density is bounded, and
    // it does not converge for K, whose variational density grows like 1/rho at a
    // vorticity null.
    if let (Ok(vk), Ok(ek), Ok(vl), Ok(el)) =
        (s.col("V_K"), s.col("E_K"), s.col("V_L32"), s.col("E_L32"))
    {
        let l32 = s.col("L32")?.to_vec();
        let dl = ddt(&t, &l32);
        let mut worst_k: f64 = 0.0;
        let mut worst_l: f64 = 0.0;
        let mut checked = 0usize;
        for i in 1..s.n - 1 {
            if !(ek[i].is_finite() && dk[i].is_finite()) {
                continue;
            }
            let pk = ek[i] + nu * vk[i];
            worst_k = worst_k.max((pk - dk[i]).abs() / pk.abs().max(dk[i].abs()).max(1e-30));
            let pl = el[i] + nu * vl[i];
            worst_l = worst_l.max((pl - dl[i]).abs() / pl.abs().max(dl[i].abs()).max(1e-30));
            checked += 1;
        }
        println!(
            "  state-space split against the time derivative over {checked} points: \
worst relative gap {worst_k:.3e} for K, {worst_l:.3e} for L32"
        );
    }

    println!("\n-- 3. best monotone combination of the reflection-even trio");
    let rows: Vec<[f64; 3]> = (0..s.n).map(|i| [dk[i], da[i], dbf[i]]).collect();
    let comb = best_monotone_combination(&rows);
    println!(
        "  c = ({:+.6}, {:+.6}, {:+.6}) on (K, A, Bf); residual min-max = {:+.6e}",
        comb.c[0], comb.c[1], comb.c[2], comb.residual
    );
    println!(
        "  {}",
        if comb.residual < 0.0 {
            "a monotone combination EXISTS on this trajectory"
        } else {
            "NO combination decreases at every recorded time"
        }
    );
    // The three axis directions, for comparison, and their sign-flipped partners.
    for (nm, c) in [
        ("K alone", [1.0, 0.0, 0.0]),
        ("-K alone", [-1.0, 0.0, 0.0]),
        ("A alone", [0.0, 1.0, 0.0]),
        ("Bf alone", [0.0, 0.0, 1.0]),
    ] {
        let normed: Vec<f64> = rows
            .iter()
            .filter(|q| q.iter().all(|x| x.is_finite()))
            .map(|q| {
                let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt().max(1e-300);
                (q[0] * c[0] + q[1] * c[1] + q[2] * c[2]) / n
            })
            .collect();
        let w = normed.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        println!("    {nm:>9}: max normalised rate {w:+.6e}");
    }

    println!("\n-- 4. near-null concentration and resolution");
    for nm in [
        "null_frac_10",
        "null_frac_1",
        "null_frac_floor",
        "k_frac_null_10",
        "k_frac_null_1",
        "infl_frac_res",
        "infl_frac_floor",
        "div_residual",
        "tail_frac_d1",
        "tail_frac_d3",
    ] {
        let v = s.col(nm)?;
        let fin: Vec<f64> = v.iter().cloned().filter(|x| x.is_finite()).collect();
        let mean = fin.iter().sum::<f64>() / fin.len() as f64;
        println!(
            "  {nm:>16}: first {:.4e}  mean {:.4e}  max {:.4e}  last {:.4e}",
            v[0],
            mean,
            fin.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
            v[s.n - 1]
        );
    }
    Ok(())
}

/// Linear interpolation of `f(t)` onto a new time grid, with `NaN` outside the range.
fn interp(t: &[f64], f: &[f64], at: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(at.len());
    for &x in at.iter() {
        if x < t[0] || x > t[t.len() - 1] {
            out.push(f64::NAN);
            continue;
        }
        let mut i = 0usize;
        while i + 2 < t.len() && t[i + 1] < x {
            i += 1;
        }
        let w = if t[i + 1] > t[i] {
            (x - t[i]) / (t[i + 1] - t[i])
        } else {
            0.0
        };
        out.push(f[i] * (1.0 - w) + f[i + 1] * w);
    }
    out
}

/// `V[G]` along a whole trajectory, from two runs sharing one initial condition.
///
/// The affine structure gives, for two runs started from the same `om_0`,
///
/// ```text
/// G_2(t) - G_1(t) = (nu_2 - nu_1) Int_0^t V[G](om(s)) ds + O((nu_2 - nu_1)^2),
/// ```
///
/// so differentiating the difference in time returns `V[G]` along the trajectory,
/// to first order in the viscosity spread. Every quantity in it is a VALUE of `G`,
/// so nothing forms a variation, and the two runs' grid-quadrature errors track one
/// another while the two states stay close. That closeness is also the limit of the
/// method: the `O((nu_2 - nu_1)^2)` remainder grows with `t`, so the reading is
/// trustworthy early and degrades as the trajectories separate.
///
/// Reported against the probe-integration `Vi_G` of the lower-viscosity run, which
/// has no such remainder, so the two disagree exactly where the remainder bites.
pub fn compare(a: &Path, b: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let sa = Series::read(a)?;
    let sb = Series::read(b)?;
    let nua = sa.col("nu")?[0];
    let nub = sb.col("nu")?[0];
    if (nua - nub).abs() < 1e-30 {
        return Err("the two runs share a viscosity, so the split cannot be read".into());
    }
    let ta = sa.col("time")?.to_vec();
    let tb = sb.col("time")?.to_vec();
    println!("== two-viscosity reading of V[G] ==");
    println!("  {} at nu = {:.4e}", a.display(), nua);
    println!("  {} at nu = {:.4e}", b.display(), nub);
    let tmax = ta[ta.len() - 1].min(tb[tb.len() - 1]);
    let grid: Vec<f64> = ta.iter().cloned().filter(|x| *x <= tmax).collect();
    println!("  common range 0 to {:.4}, {} points", tmax, grid.len());
    for nm in ["K", "R", "L32"] {
        let fa = interp(&ta, sa.col(nm)?, &grid);
        let fb = interp(&tb, sb.col(nm)?, &grid);
        let diff: Vec<f64> = fa
            .iter()
            .zip(fb.iter())
            .map(|(x, y)| (y - x) / (nub - nua))
            .collect();
        let v = ddt(&grid, &diff);
        // Endpoints use a one-sided difference and are excluded from the statistics.
        let fin: Vec<(f64, f64)> = grid
            .iter()
            .zip(v.iter())
            .enumerate()
            .filter(|(i, (_, x))| *i > 0 && *i + 1 < grid.len() && x.is_finite())
            .map(|(_, (t, x))| (*t, *x))
            .collect();
        let neg = fin.iter().filter(|(_, x)| *x < 0.0).count();
        println!(
            "  V[{nm}]: {} points, negative at {}, range [{:.4e}, {:.4e}]",
            fin.len(),
            neg,
            fin.iter().map(|p| p.1).fold(f64::INFINITY, f64::min),
            fin.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max)
        );
        // One line per probe row of the lower-viscosity run, so the two independent
        // readings of the same quantity sit side by side.
        let vi = sa.col(&format!("Vi_{nm}")).unwrap_or(&[]);
        let mut shown = 0usize;
        for (i, tv) in ta.iter().enumerate() {
            if i >= vi.len() || !vi[i].is_finite() || *tv > tmax {
                continue;
            }
            let two = v.get(i).copied().unwrap_or(f64::NAN);
            let rel = (two - vi[i]).abs() / vi[i].abs().max(1e-300);
            println!(
                "    t {tv:8.4}  two-viscosity {two:+12.5e}   probe {:+12.5e}   relative {rel:8.2e}",
                vi[i]
            );
            shown += 1;
            if shown >= 16 {
                println!(
                    "    ... {} further probe rows not listed",
                    ta.iter()
                        .enumerate()
                        .filter(|(j, x)| *j < vi.len() && vi[*j].is_finite() && **x <= tmax)
                        .count()
                        - shown
                );
                break;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sphere_search_finds_a_monotone_direction_when_one_exists() {
        // Rows all lying in the half space c* . r < 0 for c* = (0, 0, -1) normalised:
        // every row has a positive third component, so c* = -e3 makes every product
        // negative and the search must report a negative residual.
        let rows: Vec<[f64; 3]> = (0..40)
            .map(|i| {
                let a = i as f64 * 0.157;
                [a.cos(), a.sin(), 2.0 + 0.5 * (3.0 * a).cos()]
            })
            .collect();
        let c = best_monotone_combination(&rows);
        println!("found c = {:?}, residual {:.6e}", c.c, c.residual);
        assert!(c.residual < 0.0, "residual {:.3e}", c.residual);
        assert!(
            c.c[2] < -0.5,
            "the search should point down e3, got {:?}",
            c.c
        );
    }

    #[test]
    fn the_sphere_search_reports_no_direction_when_none_exists() {
        // COUNTER-TEST: the six axis directions leave no half space free, so every
        // unit c has some row with a nonnegative product and the residual must be
        // positive. Without this the previous test would pass on a search that always
        // reported success.
        let rows: Vec<[f64; 3]> = vec![
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        let c = best_monotone_combination(&rows);
        println!("residual {:.6e}", c.residual);
        assert!(c.residual > 0.5, "residual {:.3e}", c.residual);
    }

    #[test]
    fn the_nonuniform_time_derivative_is_exact_on_a_quadratic() {
        // The three-point rule on a non-uniform grid is exact on quadratics, which is
        // what makes its truncation O(h_- h_+ f'''). The timestep is CFL-set and moves,
        // so a uniform-grid rule would be first order here.
        let t: Vec<f64> = vec![0.0, 0.1, 0.25, 0.3, 0.55, 0.6];
        let f: Vec<f64> = t.iter().map(|x| 3.0 * x * x - 2.0 * x + 7.0).collect();
        let d = ddt(&t, &f);
        for i in 1..t.len() - 1 {
            let exact = 6.0 * t[i] - 2.0;
            assert!(
                (d[i] - exact).abs() < 1e-12,
                "at i={i}: {} vs {exact}",
                d[i]
            );
        }
        // COUNTER-TEST: a uniform-grid centred difference on the same non-uniform
        // samples is NOT exact, so the rule above is doing work.
        let naive = (f[2] - f[0]) / (2.0 * (t[1] - t[0]));
        assert!((naive - (6.0 * t[1] - 2.0)).abs() > 0.1);
    }
}
