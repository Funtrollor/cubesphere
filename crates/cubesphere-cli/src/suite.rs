//! `cubesphere suite`: the standard transport test suite of Lauritzen et al. (2012),
//! Geosci. Model Dev. 5, 887-901.

use std::error::Error;
use std::sync::Arc;

use cubesphere_backend_cpu::CpuBackend;
use cubesphere_core::CubedSphereMesh;
use cubesphere_equations::{
    ConstantField, CorrelatedCosineBells, CosineBells, DivergentFlow, GaussianHills,
    NairLauritzenFlow, ScalarAdvection, ScalarField, SlottedCylinders, WindField,
};
use cubesphere_io::{
    compute_diagnostics, compute_mixing, filament_preservation, write_json, MixingDiagnostics,
};
use cubesphere_solver::{run_lsrk45_simulation, Limiter, NumericalFlux, SimulationConfig};
use serde::Serialize;

use crate::args::{CliOptions, Precision};
use crate::{build_mesh, output_error, CliResult};

/// `l2` error of the cosine bells that defines the "minimal" resolution.
const MINIMAL_RESOLUTION_ERROR: f64 = 0.033;

/// Errors after one period, normalized as in Appendix A of the paper.
#[derive(Debug, Clone, Copy, Serialize)]
struct Norms {
    l2: f64,
    l_inf: f64,
    /// Undershoot (negative) of the final minimum relative to the initial range.
    phi_min: f64,
    /// Overshoot (positive) of the final maximum relative to the initial range.
    phi_max: f64,
}

#[derive(Debug, Serialize)]
struct SuiteRow {
    k: usize,
    order: usize,
    /// Mean node spacing at the equator in degrees.
    spacing_deg: f64,
    gaussian_hills: Norms,
    cosine_bells: Norms,
    slotted_cylinders: Norms,
    divergent_cosine_bells: Norms,
    /// `(threshold, percentage)` at half the period.
    filaments: Vec<(f64, f64)>,
    mixing: MixingDiagnostics,
}

#[derive(Debug, Serialize)]
struct SuiteReport {
    flux: NumericalFlux,
    limiter: Limiter,
    cfl: f64,
    rows: Vec<SuiteRow>,
    minimal_resolution_deg: Option<f64>,
}

fn norms(mesh: &CubedSphereMesh<f64>, initial: &[f64], last: &[f64]) -> Norms {
    let m = compute_diagnostics(mesh, initial, last, Some(initial));
    let range = m.max_initial - m.min_initial;
    Norms {
        l2: m.l2_rel,
        l_inf: m.l_inf_rel,
        phi_min: (m.min_final - m.min_initial) / range,
        phi_max: (m.max_final - m.max_initial) / range,
    }
}

/// Runs all experiments of the suite on one mesh.
fn run_row(opts: &CliOptions, k: usize) -> Result<SuiteRow, Box<dyn Error>> {
    let mesh = build_mesh::<f64>(opts, k, opts.order)?;
    // Fields at t = 0, T/2 and T.
    let transport = |divergent: bool, initial: Arc<dyn ScalarField>| -> Result<_, String> {
        let wind: Arc<dyn WindField> = if divergent {
            Arc::new(DivergentFlow::default())
        } else {
            Arc::new(NairLauritzenFlow::default())
        };
        let limiter = match opts.limiter {
            // The initial range bounds the mixing ratio, not the density that is transported here.
            Limiter::InitialBounds if divergent => Limiter::Positivity,
            limiter => limiter,
        };
        let equation = ScalarAdvection::new(wind, initial);
        let backend = CpuBackend::from_equation(Arc::clone(&mesh), &equation).with_flux(opts.flux);
        let config = SimulationConfig {
            cfl: opts.cfl,
            save_frames: 2,
            limiter,
            ..SimulationConfig::default()
        };
        let output = run_lsrk45_simulation(&backend, &equation, &config);
        let frames = output.map_err(|err| err.to_string())?.snapshots;
        let fields: Vec<_> = frames.into_iter().map(|frame| frame.phi).collect();
        let fields: [Vec<f64>; 3] = fields.try_into().expect("two frames after the initial one");
        Ok(fields)
    };

    // The runs are independent, and small meshes use one thread each.
    let experiments: [(bool, Arc<dyn ScalarField>); 6] = [
        (false, Arc::new(GaussianHills)),
        (false, Arc::new(CosineBells)),
        (false, Arc::new(CorrelatedCosineBells)),
        (false, Arc::new(SlottedCylinders)),
        (true, Arc::new(ConstantField::default())),
        (true, Arc::new(CosineBells)),
    ];
    let results = std::thread::scope(|scope| {
        let transport = &transport;
        experiments
            .map(|(divergent, initial)| scope.spawn(move || transport(divergent, initial)))
            .map(|run| run.join().expect("transport run panicked"))
    });
    let [hills, bells, correlated, cylinders, air, tracer] = results;
    let [hills, _, hills_end] = hills?;
    let [bells, bells_mid, bells_end] = bells?;
    let [_, correlated_mid, _] = correlated?;
    let [cylinders, _, cylinders_end] = cylinders?;

    // The mixing ratio in a divergent wind is the quotient of two transported densities.
    let [_, _, air_end] = air?;
    let [_, _, tracer_end] = tracer?;
    let ratio: Vec<f64> = tracer_end
        .iter()
        .zip(&air_end)
        .map(|(q, r)| q / r)
        .collect();

    Ok(SuiteRow {
        k,
        order: opts.order,
        spacing_deg: 90.0 / (k * opts.order) as f64,
        gaussian_hills: norms(&mesh, &hills, &hills_end),
        cosine_bells: norms(&mesh, &bells, &bells_end),
        slotted_cylinders: norms(&mesh, &cylinders, &cylinders_end),
        divergent_cosine_bells: norms(&mesh, &bells, &ratio),
        filaments: (2..=20)
            .map(|i| f64::from(i) / 20.0)
            .map(|tau| (tau, filament_preservation(&mesh, &bells, &bells_mid, tau)))
            .collect(),
        mixing: compute_mixing(&mesh, &bells_mid, &correlated_mid),
    })
}

/// Spacing at which the cosine-bell error reaches 0.033, by log-log interpolation.
fn minimal_resolution(rows: &[SuiteRow]) -> Option<f64> {
    rows.windows(2).find_map(|pair| {
        let [(h0, e0), (h1, e1)] =
            [&pair[0], &pair[1]].map(|r| (r.spacing_deg.ln(), r.cosine_bells.l2.ln()));
        let target = MINIMAL_RESOLUTION_ERROR.ln();
        let crosses = (e0.min(e1)..=e0.max(e1)).contains(&target) && e0 != e1;
        crosses.then(|| (h0 + (target - e0) / (e1 - e0) * (h1 - h0)).exp())
    })
}

fn print_norms(title: &str, rows: &[SuiteRow], select: impl Fn(&SuiteRow) -> Norms) {
    println!("\n{title}");
    println!("|   K | spacing |      l2 | order |    linf | order |   phi_min |   phi_max |");
    println!("|----:|--------:|--------:|------:|--------:|------:|----------:|----------:|");
    let mut previous: Option<(f64, Norms)> = None;
    for row in rows {
        let n = select(row);
        let order = |error: fn(&Norms) -> f64| match &previous {
            Some((h, last)) => format!(
                "{:.2}",
                (error(last) / error(&n)).ln() / (h / row.spacing_deg).ln()
            ),
            None => "-".to_string(),
        };
        println!(
            "| {:>3} | {:>6.3}\u{b0} | {:.1e} | {:>5} | {:.1e} | {:>5} | {:>+9.2e} | {:>+9.2e} |",
            row.k,
            row.spacing_deg,
            n.l2,
            order(|n| n.l2),
            n.l_inf,
            order(|n| n.l_inf),
            n.phi_min,
            n.phi_max
        );
        previous = Some((row.spacing_deg, n));
    }
}

pub fn cmd_suite(opts: &CliOptions) -> CliResult {
    if opts.precision == Precision::F32 {
        return Err("suite always runs in f64; drop --precision f32".into());
    }
    println!(
        "=== Standard Transport Test Suite (p={}, {:?}, cfl={}, flux={}, limiter={}) ===",
        opts.order, opts.projection, opts.cfl, opts.flux, opts.limiter
    );
    let rows = opts
        .ks
        .iter()
        .map(|&k| run_row(opts, k))
        .collect::<Result<Vec<_>, _>>()?;

    print_norms("1. Gaussian hills (order of convergence)", &rows, |r| {
        r.gaussian_hills
    });
    print_norms("2. Cosine bells", &rows, |r| r.cosine_bells);
    let minimal = minimal_resolution(&rows);
    match minimal {
        Some(h) => println!("Minimal resolution (l2 = 0.033): {h:.2}\u{b0}"),
        None => println!("Minimal resolution (l2 = 0.033): not bracketed by --ks"),
    }

    println!("\n3. Filament preservation at T/2 (percent; 100 is exact)");
    println!("|   K | tau=0.1 |     0.2 |     0.4 |     0.6 |     0.8 |     0.9 |");
    println!("|----:|--------:|--------:|--------:|--------:|--------:|--------:|");
    for row in &rows {
        print!("| {:>3} |", row.k);
        for index in [0, 2, 6, 10, 14, 16] {
            print!(" {:>7.2} |", row.filaments[index].1);
        }
        println!();
    }

    print_norms("4. Slotted cylinders", &rows, |r| r.slotted_cylinders);

    println!("\n5. Mixing of correlated tracers at T/2");
    println!("|   K | real (l_r) | range-preserving (l_u) | overshooting (l_o) |");
    println!("|----:|-----------:|-----------------------:|-------------------:|");
    for row in &rows {
        let m = &row.mixing;
        println!(
            "| {:>3} |  {:>9.2e} | {:>22.2e} | {:>18.2e} |",
            row.k, m.real, m.range_preserving, m.overshooting
        );
    }

    print_norms("6. Divergent wind, cosine bells", &rows, |r| {
        r.divergent_cosine_bells
    });

    if let Some(path) = &opts.json_out {
        let report = SuiteReport {
            flux: opts.flux,
            limiter: opts.limiter,
            cfl: opts.cfl,
            rows,
            minimal_resolution_deg: minimal,
        };
        write_json(path, &report).map_err(output_error(path))?;
        println!("\nWrote JSON report : {path}");
    }
    Ok(())
}
