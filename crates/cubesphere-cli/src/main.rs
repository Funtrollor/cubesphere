//! Command-line runner, convergence driver, and throughput benchmark.

use std::env;
use std::error::Error;
use std::f64::consts::PI;
use std::io;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use cubesphere_backend_cpu::CpuBackend;
use cubesphere_core::{CubedSphereMesh, FloatScalar, MeshConfig};
use cubesphere_equations::{
    ConstantField, CorrelatedCosineBells, CosineBell, CosineBells, DivergentFlow, GaussianBell,
    GaussianHills, InitialKind, NairLauritzenFlow, ScalarAdvection, ScalarField, SlottedCylinders,
    SolidBodyRotation, TwinGaussianBells, WindKind,
};
use cubesphere_io::{
    compute_diagnostics, compute_energy, format_convergence_table,
    format_temporal_convergence_table, populate_convergence_orders,
    populate_temporal_convergence_orders, write_convergence_csv, write_json, write_vtu,
    ConvergenceRow, ErrorMetrics, PvdSeries,
};
use cubesphere_solver::{
    run_lsrk45_observed, run_lsrk45_with_dt, ComputeBackend, Limiter, NumericalFlux,
    SimulationConfig, DIVERGENCE_CHECK_INTERVAL,
};
use serde::Serialize;

mod args;
mod suite;

use args::{parse_args, print_usage, CliOptions, ConvergeMode, Precision};

type CliResult = Result<(), Box<dyn Error>>;

/// Names the file in an output error; the OS message alone does not.
fn output_error(path: &str) -> impl Fn(io::Error) -> String + '_ {
    move |err| format!("cannot write '{path}': {err}")
}

/// Discrete energy `E(t) = \int phi^2 dS` sampled at a recorded snapshot.
#[derive(Debug, Clone, Copy, Serialize)]
struct EnergySample {
    step: usize,
    time: f64,
    energy: f64,
}

/// JSON report of `run`: the diagnostic metrics (flattened at the top level, as before),
/// the interface flux, and the energy history when `--frames` is used.
#[derive(Debug, Serialize)]
struct RunReport {
    flux: NumericalFlux,
    limiter: Limiter,
    #[serde(flatten)]
    metrics: ErrorMetrics,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    energy_history: Vec<EnergySample>,
}

fn build_equation(opts: &CliOptions) -> ScalarAdvection {
    let initial_kind = opts.initial.unwrap_or(match opts.wind {
        WindKind::SolidBody => InitialKind::GaussianBell,
        WindKind::Deformational | WindKind::Divergent => InitialKind::TwinGaussian,
    });

    let initial: Arc<dyn ScalarField> = match initial_kind {
        InitialKind::GaussianBell => {
            let mut bell = GaussianBell::default();
            if let Some(sr) = opts.sigma_ratio {
                bell.sigma_ratio = sr;
            }
            Arc::new(bell)
        }
        InitialKind::CosineBell => Arc::new(CosineBell::default()),
        InitialKind::TwinGaussian => {
            let mut twin = TwinGaussianBells::default();
            if let Some(sr) = opts.sigma_ratio {
                twin.sigma_ratio = sr;
            }
            Arc::new(twin)
        }
        InitialKind::SlottedCylinders => Arc::new(SlottedCylinders),
        InitialKind::GaussianHills => Arc::new(GaussianHills),
        InitialKind::CosineBells => Arc::new(CosineBells),
        InitialKind::CorrelatedCosineBells => Arc::new(CorrelatedCosineBells),
        InitialKind::Constant => Arc::new(ConstantField::default()),
    };

    match opts.wind {
        WindKind::SolidBody => {
            ScalarAdvection::solid_body(SolidBodyRotation::new(opts.alpha0, None), initial)
        }
        WindKind::Deformational => {
            ScalarAdvection::new(Arc::new(NairLauritzenFlow::default()), initial)
        }
        WindKind::Divergent => ScalarAdvection::new(Arc::new(DivergentFlow::default()), initial),
    }
}

/// Builds a validated mesh with `k` elements per edge and order `p`.
fn build_mesh<T: FloatScalar>(
    opts: &CliOptions,
    k: usize,
    p: usize,
) -> Result<Arc<CubedSphereMesh<T>>, Box<dyn Error>> {
    let config = MeshConfig {
        radius: opts.radius,
        num_elem_per_face: k,
        poly_order: p,
        projection: opts.projection,
    };
    config.validate()?;
    Ok(Arc::new(CubedSphereMesh::from_config(config)))
}

fn cmd_info(opts: &CliOptions) -> CliResult {
    let mesh = build_mesh::<f64>(opts, opts.k, opts.order)?;
    let cfg = mesh.config;
    let area = mesh.surface_area();
    let exact_area = 4.0 * PI * opts.radius * opts.radius;
    let rel_err = (area - exact_area).abs() / exact_area;

    println!("=== Cubed-Sphere Mesh Info ===");
    println!("Projection        : {:?}", cfg.projection);
    println!("Radius (R)        : {:.6}", cfg.radius);
    println!("Elements / edge K : {}", cfg.num_elem_per_face);
    println!("Total elements    : {} (6 x K^2)", mesh.n_elems);
    println!(
        "Polynomial order  : p = {} ({} x {} LGL nodes)",
        cfg.poly_order, mesh.n_nodes_1d, mesh.n_nodes_1d
    );
    println!("Total DOFs        : {}", mesh.total_nodes);
    println!("Quadrature area   : {area:.12}");
    println!("Exact area (4piR2): {exact_area:.12}");
    println!("Area rel error    : {rel_err:.3e}");
    Ok(())
}

fn run_typed<T: FloatScalar>(opts: &CliOptions, label: &str) -> CliResult {
    let mesh = build_mesh::<T>(opts, opts.k, opts.order)?;
    let equation = build_equation(opts);
    let backend = CpuBackend::from_equation(Arc::clone(&mesh), &equation).with_flux(opts.flux);

    let sim_cfg = SimulationConfig {
        cfl: opts.cfl,
        periods: opts.periods,
        t_final: None,
        save_frames: opts.frames,
        limiter: opts.limiter,
    };

    // Frames are written and measured as they arrive, so memory use does not grow with --frames.
    let mut series = match &opts.pvd_dir {
        Some(dir) => Some(PvdSeries::create(dir, "frame").map_err(output_error(dir))?),
        None => None,
    };
    let mut series_result = Ok(());
    let mut energy_history = Vec::new();
    let output = run_lsrk45_observed(&backend, &equation, &sim_cfg, opts.dt, |frame| {
        energy_history.push(EnergySample {
            step: frame.step,
            time: frame.time,
            energy: compute_energy(&mesh, &frame.phi),
        });
        if let (Some(series), Ok(())) = (&mut series, &series_result) {
            series_result = series.push(frame.time, &mesh, &[("phi", &frame.phi)]);
        }
    })?;
    if let Some(dir) = &opts.pvd_dir {
        series_result.map_err(output_error(dir))?;
    }
    let exact = equation.evaluate_exact(&mesh, output.t_final);
    let metrics = compute_diagnostics(
        &mesh,
        &output.initial,
        &output.final_state,
        exact.as_deref(),
    );
    let dof_stages = (mesh.total_nodes as f64) * (output.steps as f64) * 5.0;
    let mdofs_per_sec = if output.elapsed_secs > 0.0 {
        dof_stages / (output.elapsed_secs * 1e6)
    } else {
        0.0
    };

    println!("=== Simulation Summary ({label}) ===");
    println!(
        "Mesh              : K={}, p={}, {} elems, {} DOFs ({:?})",
        opts.k, opts.order, mesh.n_elems, mesh.total_nodes, opts.projection
    );
    println!(
        "Physics           : wind={}, initial={}, periods={}, flux={}, limiter={}",
        equation.wind().name(),
        equation.initial().name(),
        opts.periods,
        opts.flux,
        opts.limiter
    );
    println!(
        "Time integration  : dt={:.6e}, steps={}, T_final={:.6}",
        output.dt, output.steps, output.t_final
    );
    println!(
        "Performance       : {:.4}s elapsed ({:.2} MDOF-stages/s)",
        output.elapsed_secs, mdofs_per_sec
    );
    println!(
        "Mass conservation : M(0)={:.12e}, M(T)={:.12e}, rel_err={:.3e}",
        metrics.mass_initial, metrics.mass_final, metrics.mass_rel_err
    );
    println!(
        "Energy (int phi^2): E(0)={:.12e}, E(T)={:.12e}, rel_change={:+.3e}",
        metrics.energy_initial, metrics.energy_final, metrics.energy_rel_change
    );
    println!(
        "Extrema           : init=[{:.6e}, {:.6e}], final=[{:.6e}, {:.6e}]",
        metrics.min_initial, metrics.max_initial, metrics.min_final, metrics.max_final
    );
    if !metrics.l2_rel.is_nan() {
        println!(
            "Accuracy errors   : L1_rel={:.4e}, L2_rel={:.4e}, L2_abs={:.4e}, Linf={:.4e}",
            metrics.l1_rel, metrics.l2_rel, metrics.l2_abs, metrics.l_inf
        );
    }

    if !energy_history.is_empty() {
        println!("Energy history    : {} snapshots", energy_history.len());
        for s in &energy_history {
            println!(
                "    step {:>8}  t={:.6}  E={:.12e}  E/E(0)-1={:+.3e}",
                s.step,
                s.time,
                s.energy,
                s.energy / metrics.energy_initial - 1.0
            );
        }
    }

    if let Some(vtk_path) = &opts.vtk_out {
        let mut fields: Vec<(&str, &[T])> = vec![
            ("phi", &output.final_state),
            ("initial", &output.initial),
            ("sqrt_g", &mesh.sqrt_g),
        ];
        let err_vec: Option<Vec<T>> = exact.as_ref().map(|ex| {
            output
                .final_state
                .iter()
                .zip(ex.iter())
                .map(|(&f, &e)| f - e)
                .collect()
        });
        if let Some(ex) = exact.as_ref() {
            fields.push(("exact", ex));
        }
        if let Some(ev) = err_vec.as_ref() {
            fields.push(("error", ev));
        }
        write_vtu(vtk_path, &mesh, &fields).map_err(output_error(vtk_path))?;
        println!("Wrote VTK output  : {vtk_path}");
    }

    if let Some(series) = &series {
        println!(
            "Wrote PVD series  : {} ({} frames)",
            series.path().display(),
            series.n_frames()
        );
    }

    if let Some(json_path) = &opts.json_out {
        let report = RunReport {
            flux: opts.flux,
            limiter: opts.limiter,
            metrics,
            energy_history,
        };
        write_json(json_path, &report).map_err(output_error(json_path))?;
        println!("Wrote JSON report : {json_path}");
    }
    Ok(())
}

fn cmd_converge(opts: &CliOptions) -> CliResult {
    if opts.precision == Precision::F32 {
        return Err("converge always runs in f64; drop --precision f32".into());
    }
    let equation = build_equation(opts);
    let sim_cfg = SimulationConfig {
        cfl: opts.cfl,
        periods: opts.periods,
        t_final: None,
        save_frames: 0,
        limiter: opts.limiter,
    };

    println!(
        "=== Convergence Study ({:?}, wind={}, initial={}, {:?}, alpha0={:.3} rad, flux={}, limiter={}) ===",
        opts.mode,
        equation.wind().name(),
        equation.initial().name(),
        opts.projection,
        opts.alpha0,
        opts.flux,
        opts.limiter
    );

    // (K, p, fixed dt) of every run
    let cases: Vec<(usize, usize, Option<f64>)> = match opts.mode {
        ConvergeMode::PRefinement => opts.orders.iter().map(|&p| (opts.k, p, opts.dt)).collect(),
        ConvergeMode::HRefinement => opts.ks.iter().map(|&k| (k, opts.order, opts.dt)).collect(),
        ConvergeMode::TRefinement => {
            let dts = opts.dts.iter();
            dts.map(|&dt| (opts.k, opts.order, Some(dt))).collect()
        }
    };
    let simulate = |k, p, dt| -> Result<_, Box<dyn Error>> {
        let mesh = build_mesh::<f64>(opts, k, p)?;
        let backend = CpuBackend::from_equation(Arc::clone(&mesh), &equation).with_flux(opts.flux);
        let out = run_lsrk45_with_dt(&backend, &equation, &sim_cfg, dt)?;
        Ok((mesh, out))
    };

    let total_start = Instant::now();
    let reference = match (opts.reference, opts.mode) {
        (None, _) => None,
        (Some(_), ConvergeMode::TRefinement) => {
            return Err(
                "--reference measures spatial errors; use it with --mode p or --mode h".into(),
            );
        }
        (Some((k, p)), _) => {
            let (mesh, out) = simulate(k, p, opts.dt)?;
            println!(
                "Reference run     : K={k}, p={p}, {} steps, {:.3}s",
                out.steps, out.elapsed_secs
            );
            Some((mesh, out.final_state))
        }
    };

    let mut rows = Vec::with_capacity(cases.len());
    for (k, p, dt) in cases {
        let (mesh, out) = simulate(k, p, dt)?;
        let expected = match &reference {
            Some((ref_mesh, field)) => ref_mesh.interpolate_to(field, &mesh),
            None => equation.evaluate_exact(&mesh, out.t_final).ok_or_else(|| {
                format!(
                    "no exact solution at t = {:.6} (only at whole periods for this wind); \
                     use whole --periods, or --reference <K,p> with --mode p or h",
                    out.t_final
                )
            })?,
        };
        let m = compute_diagnostics(&mesh, &out.initial, &out.final_state, Some(&expected));
        rows.push(ConvergenceRow {
            k,
            poly_order: p,
            total_dofs: mesh.total_nodes,
            dt: out.dt,
            steps: out.steps,
            elapsed_secs: out.elapsed_secs,
            l1_rel: m.l1_rel,
            l2_abs: m.l2_abs,
            l2_rel: m.l2_rel,
            order_l2: None,
            l_inf: m.l_inf,
            order_linf: None,
            mass_rel_err: m.mass_rel_err,
        });
    }

    let table = if opts.mode == ConvergeMode::TRefinement {
        populate_temporal_convergence_orders(&mut rows);
        format_temporal_convergence_table(&rows)
    } else {
        populate_convergence_orders(&mut rows, opts.mode == ConvergeMode::HRefinement);
        format_convergence_table(&rows)
    };
    println!("\n{table}");
    println!(
        "Total wall-clock time across {} runs: {:.3}s",
        rows.len(),
        total_start.elapsed().as_secs_f64()
    );

    if let Some(csv_path) = &opts.csv_out {
        write_convergence_csv(csv_path, &rows).map_err(output_error(csv_path))?;
        println!("Wrote CSV report: {csv_path}");
    }
    Ok(())
}

fn bench_typed<T: FloatScalar>(opts: &CliOptions, label: &str) -> CliResult {
    let mesh = build_mesh::<T>(opts, opts.k, opts.order)?;
    let eq = build_equation(opts);
    let backend = CpuBackend::from_equation(Arc::clone(&mesh), &eq).with_flux(opts.flux);

    let init = eq.evaluate_initial(&mesh);
    let mut u = backend.upload(&init)?;
    let mut du = backend.allocate_zeros(mesh.total_nodes)?;
    let mut rhs = backend.allocate_zeros(mesh.total_nodes)?;

    let dt = 1e-4;
    // Warmup
    backend.lsrk45_step(&mut u, &mut du, &mut rhs, 0.0, dt)?;

    // Same batch size as a simulation without output frames.
    let steps: Vec<_> = (0..opts.bench_steps).map(|s| (s as f64 * dt, dt)).collect();
    let start = Instant::now();
    for batch in steps.chunks(DIVERGENCE_CHECK_INTERVAL) {
        backend.lsrk45_steps(&mut u, &mut du, &mut rhs, batch, None)?;
    }
    let elapsed = start.elapsed().as_secs_f64();

    let stages = (opts.bench_steps as f64) * 5.0;
    let total_dof_stages = (mesh.total_nodes as f64) * stages;
    println!(
        "[{label}] K={:<2}, p={:<2}, DOFs={:<7} | {:>4} steps ({:>5.0} stages) in {:>7.4}s | {:>7.3} ms/step | {:>7.2} MDOF-stages/s",
        opts.k,
        opts.order,
        mesh.total_nodes,
        opts.bench_steps,
        stages,
        elapsed,
        (elapsed * 1e3) / (opts.bench_steps as f64),
        total_dof_stages / (elapsed * 1e6)
    );
    Ok(())
}

fn run_command(command: &str, options: &[String]) -> CliResult {
    let opts = parse_args(options)?;
    match (command, opts.precision) {
        ("info", _) => cmd_info(&opts),
        ("run", Precision::F64) => run_typed::<f64>(&opts, "f64"),
        ("run", Precision::F32) => run_typed::<f32>(&opts, "f32"),
        ("converge", _) => cmd_converge(&opts),
        ("suite", _) => suite::cmd_suite(&opts),
        ("bench", precision) => {
            println!(
                "=== CPU Rayon Throughput Benchmark ({:?}) ===",
                opts.projection
            );
            match precision {
                Precision::F64 => bench_typed::<f64>(&opts, "f64"),
                Precision::F32 => bench_typed::<f32>(&opts, "f32"),
            }
        }
        (other, _) => Err(format!("unknown subcommand '{other}'").into()),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let has = |flags: [&str; 2]| args.iter().any(|a| flags.contains(&a.as_str()));
    if args.is_empty() || has(["-h", "--help"]) {
        print_usage();
        return ExitCode::SUCCESS;
    }
    if has(["-V", "--version"]) {
        println!("cubesphere {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }
    match run_command(&args[0], &args[1..]) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("Error: {err}\nRun `cubesphere --help` for usage.");
            ExitCode::FAILURE
        }
    }
}
