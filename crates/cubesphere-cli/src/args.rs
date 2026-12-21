//! Command-line options.

use std::env;
use std::f64::consts::FRAC_PI_4;
use std::fmt::Display;
use std::str::FromStr;

use cubesphere_backend_cpu::MAX_ORDER;
use cubesphere_core::ProjectionKind;
use cubesphere_equations::{InitialKind, WindKind};
use cubesphere_solver::{Limiter, NumericalFlux, DEFAULT_CFL};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    F64,
    F32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::enum_variant_names)]
pub enum ConvergeMode {
    PRefinement,
    HRefinement,
    TRefinement,
}

#[derive(Debug, Clone)]
pub struct CliOptions {
    pub k: usize,
    pub order: usize,
    pub radius: f64,
    pub projection: ProjectionKind,
    pub wind: WindKind,
    pub initial: Option<InitialKind>,
    pub alpha0: f64,
    pub cfl: f64,
    pub periods: f64,
    pub dt: Option<f64>,
    pub sigma_ratio: Option<f64>,
    pub precision: Precision,
    pub flux: NumericalFlux,
    pub limiter: Limiter,
    pub vtk_out: Option<String>,
    pub pvd_dir: Option<String>,
    pub frames: usize,
    pub json_out: Option<String>,
    pub csv_out: Option<String>,
    pub mode: ConvergeMode,
    pub orders: Vec<usize>,
    pub ks: Vec<usize>,
    pub dts: Vec<f64>,
    pub reference: Option<(usize, usize)>,
    pub bench_steps: usize,
}

impl Default for CliOptions {
    fn default() -> Self {
        Self {
            k: 4,
            order: 6,
            radius: 1.0,
            projection: ProjectionKind::Equiangular,
            wind: WindKind::SolidBody,
            initial: None,
            alpha0: FRAC_PI_4,
            cfl: DEFAULT_CFL,
            periods: 1.0,
            dt: None,
            sigma_ratio: None,
            precision: Precision::F64,
            flux: NumericalFlux::Upwind,
            limiter: Limiter::None,
            vtk_out: None,
            pvd_dir: None,
            frames: 0,
            json_out: None,
            csv_out: None,
            mode: ConvergeMode::PRefinement,
            orders: vec![8, 10, 12, 14, 16, 18, 20, 22],
            ks: vec![2, 4, 8, 16],
            dts: vec![1.0e-3, 5.0e-4, 2.5e-4, 1.25e-4],
            reference: None,
            bench_steps: 100,
        }
    }
}

pub fn print_usage() {
    println!(
        "Cubed-Sphere Spectral Element Transport Solver (v{})

USAGE:
    cubesphere <SUBCOMMAND> [OPTIONS]

SUBCOMMANDS:
    info        Inspect multi-element mesh statistics and surface area quadrature
    run         Execute a full LSRK45 transport simulation and print diagnostics
    converge    Run h-refinement, p-refinement, or temporal dt-refinement convergence study
    suite       Standard transport test suite (Lauritzen et al. 2012) on every mesh in --ks
    bench       Benchmark parallel CPU RHS + LSRK45 throughput

COMMON OPTIONS:
    --k <N>                         Elements per face edge (default: 4; total = 6*K*K)
    --order <p>                     Polynomial order p per element (default: 6)
    --radius <R>                    Sphere radius (default: 1.0)
    --projection <kind>             equiangular | equidistant (default: equiangular)
    --wind <kind>                   solid-body | deformational | divergent (default: solid-body)
    --initial <kind>                gaussian | cosine | twin-gaussian | constant, or a test-suite field:
                                    gaussian-hills | cosine-bells | correlated-cosine-bells |
                                    slotted-cylinders
    --alpha0 <rad>                  Solid-body inclination angle in radians (default: pi/4)
    --alpha0-deg <deg>              Solid-body inclination angle in degrees
    --cfl <CFL>                     CFL factor (default: 1.25; lower it near round-off accuracy)
    --periods <P>                   Number of flow periods (default: 1.0)
    --dt <step>                     Explicit fixed time step dt overriding CFL (for `run`)
    --sigma-ratio <ratio>           Gaussian width ratio sigma/R (optional override)
    --precision <f64|f32>           Floating-point scalar type (default: f64)
    --flux <kind>                   Interface flux: upwind | central | alpha in [0,1] (default: upwind)
    --limiter <kind>                none | positivity | initial-bounds (default: none; not used by bench)

OUTPUT / CONVERGENCE / BENCH OPTIONS:
    --vtk-out <file.vtu>            Write final solution + exact/error fields to VTK .vtu
    --pvd-dir <dir>                 Write time-series .vtu/.pvd frames (use with --frames)
    --frames <N>                    Record N evenly spaced frames after the initial one (default: 0)
    --json-out <file.json>          Write JSON metrics report
    --csv-out <file.csv>            Write convergence CSV report
    --mode <p|h|t>                  Convergence refinement mode: p, h, or t (default: p)
    --orders <list>                 Comma-separated p orders (default: 8,10,12,14,16,18,20,22)
    --ks <list>                     Comma-separated K counts (default: 2,4,8,16)
    --dts <list>                    Comma-separated dt values for --mode t (default: 1e-3,5e-4,2.5e-4,1.25e-4)
    --reference <K,p>               Measure `converge` errors against a K,p reference run (modes p and h);
                                    needed when the final time has no exact solution
    --steps <N>                     Benchmark step count (default: 100)
    -h, --help                      Print this help message
    -V, --version                   Print the version

The CPU backend uses all cores; set RAYON_NUM_THREADS to limit it.",
        env!("CARGO_PKG_VERSION")
    );
}

fn parse<V: FromStr>(flag: &str, text: &str) -> Result<V, String>
where
    V::Err: Display,
{
    text.trim()
        .parse()
        .map_err(|e| format!("invalid value '{text}' for {flag}: {e}"))
}

fn parse_list<V: FromStr>(flag: &str, text: &str) -> Result<Vec<V>, String>
where
    V::Err: Display,
{
    text.split(',').map(|part| parse(flag, part)).collect()
}

/// Checks option values that the libraries do not validate themselves.
fn validate(opts: &CliOptions) -> Result<(), String> {
    let max_order = opts.orders.iter().copied().max().unwrap_or(0);
    let reference_order = opts.reference.map_or(0, |(_, p)| p);
    for order in [opts.order, max_order, reference_order] {
        if order > MAX_ORDER {
            return Err(format!("polynomial order {order} exceeds {MAX_ORDER}"));
        }
    }
    if !opts.alpha0.is_finite() {
        return Err(format!("--alpha0 must be finite, got {}", opts.alpha0));
    }
    if let Some(sr) = opts.sigma_ratio {
        if !(sr.is_finite() && sr > 0.0) {
            return Err(format!(
                "--sigma-ratio must be finite and positive, got {sr}"
            ));
        }
    }
    if opts.pvd_dir.is_some() && opts.frames == 0 {
        return Err("--pvd-dir needs --frames <N> with N >= 1".into());
    }
    if opts.bench_steps == 0 {
        return Err("--steps must be at least 1".into());
    }
    Ok(())
}

pub fn parse_args(args: &[String]) -> Result<CliOptions, String> {
    let mut opts = CliOptions::default();
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        let flag = flag.as_str();
        let mut value = || {
            args.next()
                .map(String::as_str)
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag {
            "--k" => opts.k = parse(flag, value()?)?,
            "--order" => opts.order = parse(flag, value()?)?,
            "--radius" => opts.radius = parse(flag, value()?)?,
            "--projection" => {
                opts.projection = match value()? {
                    "equiangular" => ProjectionKind::Equiangular,
                    "equidistant" => ProjectionKind::Equidistant,
                    other => return Err(format!("unknown --projection '{other}'")),
                }
            }
            "--wind" => {
                opts.wind = match value()? {
                    "solid-body" | "solid_body" => WindKind::SolidBody,
                    "deformational" | "nair-lauritzen" | "nair_lauritzen" => {
                        WindKind::Deformational
                    }
                    "divergent" => WindKind::Divergent,
                    other => return Err(format!("unknown --wind '{other}'")),
                }
            }
            "--initial" => {
                opts.initial = Some(match value()? {
                    "gaussian" | "gaussian-bell" => InitialKind::GaussianBell,
                    "cosine" | "cosine-bell" => InitialKind::CosineBell,
                    "twin-gaussian" | "twin" => InitialKind::TwinGaussian,
                    "gaussian-hills" => InitialKind::GaussianHills,
                    "cosine-bells" => InitialKind::CosineBells,
                    "correlated-cosine-bells" => InitialKind::CorrelatedCosineBells,
                    "slotted-cylinders" | "slotted" => InitialKind::SlottedCylinders,
                    "constant" | "const" => InitialKind::Constant,
                    other => return Err(format!("unknown --initial '{other}'")),
                })
            }
            "--alpha0" => opts.alpha0 = parse(flag, value()?)?,
            "--alpha0-deg" => opts.alpha0 = parse::<f64>(flag, value()?)?.to_radians(),
            "--cfl" => opts.cfl = parse(flag, value()?)?,
            "--periods" => opts.periods = parse(flag, value()?)?,
            "--dt" => opts.dt = Some(parse(flag, value()?)?),
            "--sigma-ratio" => opts.sigma_ratio = Some(parse(flag, value()?)?),
            "--precision" => {
                opts.precision = match value()? {
                    "f64" => Precision::F64,
                    "f32" => Precision::F32,
                    other => return Err(format!("unknown --precision '{other}'")),
                }
            }
            "--flux" => opts.flux = parse(flag, value()?)?,
            "--limiter" => opts.limiter = parse(flag, value()?)?,
            "--vtk-out" => opts.vtk_out = Some(value()?.to_string()),
            "--pvd-dir" => opts.pvd_dir = Some(value()?.to_string()),
            "--frames" => opts.frames = parse(flag, value()?)?,
            "--json-out" => opts.json_out = Some(value()?.to_string()),
            "--csv-out" => opts.csv_out = Some(value()?.to_string()),
            "--mode" => {
                opts.mode = match value()? {
                    "p" | "p-refinement" => ConvergeMode::PRefinement,
                    "h" | "h-refinement" => ConvergeMode::HRefinement,
                    "t" | "dt" | "temporal" | "t-refinement" => ConvergeMode::TRefinement,
                    other => return Err(format!("unknown --mode '{other}'")),
                }
            }
            "--orders" => opts.orders = parse_list(flag, value()?)?,
            "--ks" => opts.ks = parse_list(flag, value()?)?,
            "--dts" => opts.dts = parse_list(flag, value()?)?,
            "--reference" => {
                opts.reference = match parse_list(flag, value()?)?[..] {
                    [k, p] => Some((k, p)),
                    _ => return Err("--reference expects two integers: K,p".into()),
                }
            }
            "--steps" => opts.bench_steps = parse(flag, value()?)?,
            other => return Err(format!("unrecognized option '{other}'")),
        }
    }
    validate(&opts)?;
    Ok(opts)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_words(line: &str) -> Result<CliOptions, String> {
        let words: Vec<String> = line.split_whitespace().map(String::from).collect();
        parse_args(&words)
    }

    #[test]
    fn test_values_are_parsed() {
        let opts = parse_words(
            "--k 3 --order 5 --alpha0-deg 90 --flux 0.25 --ks 2,4 --reference 8,6 --dts 1e-3,5e-4",
        )
        .unwrap();
        assert_eq!((opts.k, opts.order), (3, 5));
        assert!((opts.alpha0 - std::f64::consts::FRAC_PI_2).abs() < 1e-15);
        assert_eq!(opts.flux, NumericalFlux::Blended(0.25));
        assert_eq!(opts.ks, [2, 4]);
        assert_eq!(opts.reference, Some((8, 6)));
        assert_eq!(opts.dts, [1e-3, 5e-4]);
    }

    #[test]
    fn test_mistakes_are_rejected() {
        for line in [
            "--k",
            "--k two",
            "--bogus 1",
            "--order 4000",
            "--orders 4,4000",
            "--reference 8",
            "--sigma-ratio 0",
            "--pvd-dir out",
            "--steps 0",
            "--wind sideways",
        ] {
            assert!(parse_words(line).is_err(), "accepted '{line}'");
        }
    }
}
