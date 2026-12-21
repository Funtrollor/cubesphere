//! Properties of the limiter and the divergent wind in full simulations of the standard transport
//! test suite (Lauritzen et al., 2012, <https://doi.org/10.5194/gmd-5-887-2012>).

use std::sync::Arc;

use cubesphere_backend_cpu::CpuBackend;
use cubesphere_core::{CubedSphereMesh, MeshConfig, ProjectionKind};
use cubesphere_equations::{
    ConstantField, CorrelatedCosineBells, CosineBells, DivergentFlow, GaussianHills,
    NairLauritzenFlow, ScalarAdvection, ScalarField, SlottedCylinders, SolidBodyRotation,
    WindField,
};
use cubesphere_io::{compute_diagnostics, compute_mixing, ErrorMetrics};
use cubesphere_solver::{
    run_lsrk45_simulation, Limiter, NumericalFlux, SimulationConfig, SimulationOutput,
};

fn mesh(k: usize, p: usize) -> Arc<CubedSphereMesh<f64>> {
    Arc::new(CubedSphereMesh::from_config(MeshConfig {
        num_elem_per_face: k,
        poly_order: p,
        ..MeshConfig::default()
    }))
}

fn transport(
    mesh: &Arc<CubedSphereMesh<f64>>,
    wind: impl WindField + 'static,
    initial: impl ScalarField + 'static,
    limiter: Limiter,
) -> SimulationOutput<f64> {
    let equation = ScalarAdvection::new(Arc::new(wind), Arc::new(initial));
    let backend = CpuBackend::from_equation(Arc::clone(mesh), &equation);
    let config = SimulationConfig {
        limiter,
        save_frames: 2,
        ..SimulationConfig::default()
    };
    run_lsrk45_simulation(&backend, &equation, &config).unwrap()
}

fn errors(mesh: &CubedSphereMesh<f64>, out: &SimulationOutput<f64>) -> ErrorMetrics {
    compute_diagnostics(mesh, &out.initial, &out.final_state, Some(&out.initial))
}

#[test]
fn limiter_removes_overshoots_and_conserves_mass() {
    let mesh = mesh(8, 4);
    let flow = NairLauritzenFlow::default();
    let free = errors(
        &mesh,
        &transport(&mesh, flow, SlottedCylinders, Limiter::None),
    );
    assert!(free.min_final < 0.05 && free.max_final > 1.05);

    let out = transport(&mesh, flow, SlottedCylinders, Limiter::InitialBounds);
    let limited = errors(&mesh, &out);
    assert!(limited.min_final > 0.1 - 1e-6 && limited.max_final < 1.0 + 1e-6);
    assert!(limited.mass_rel_err < 1e-12);
    assert!(limited.l2_rel < 1.15 * free.l2_rel);
}

#[test]
fn limiter_keeps_the_accuracy_of_smooth_solutions() {
    let mesh = mesh(8, 5);
    let flow = NairLauritzenFlow::default();
    let error = |limiter| errors(&mesh, &transport(&mesh, flow, GaussianHills, limiter)).l2_rel;
    let free = error(Limiter::None);
    assert!(free < 3e-2);
    for limiter in [Limiter::Positivity, Limiter::InitialBounds] {
        assert!(error(limiter) < 1.1 * free);
    }
}

#[test]
fn limiter_eliminates_overshooting_of_correlated_tracers() {
    let mesh = mesh(8, 4);
    let mixing = |limiter| {
        let flow = NairLauritzenFlow::default();
        let chi = transport(&mesh, flow, CosineBells, limiter);
        let xi = transport(&mesh, flow, CorrelatedCosineBells, limiter);
        compute_mixing(&mesh, &chi.snapshots[1].phi, &xi.snapshots[1].phi)
    };
    let (free, limited) = (mixing(Limiter::None), mixing(Limiter::InitialBounds));
    assert!(free.overshooting > 1e-4);
    assert!(limited.overshooting < 1e-6);
}

#[test]
fn mixing_ratio_converges_in_divergent_wind() {
    let ratio_error = |k| {
        let mesh = mesh(k, 5);
        let flow = DivergentFlow::default();
        let air = transport(&mesh, flow, ConstantField::default(), Limiter::None);
        let tracer = transport(&mesh, flow, GaussianHills, Limiter::None);
        // The wind compresses the air on the way, so the density must have left its initial value.
        let mid = &air.snapshots[1].phi;
        assert!(mid.iter().any(|rho| (rho - 1.0).abs() > 0.1));
        let pairs = tracer.final_state.iter().zip(&air.final_state);
        let ratio: Vec<f64> = pairs.map(|(q, rho)| q / rho).collect();
        compute_diagnostics(&mesh, &tracer.initial, &ratio, Some(&tracer.initial)).l2_rel
    };
    let (coarse, fine) = (ratio_error(6), ratio_error(12));
    assert!(
        fine < 2e-3 && (coarse / fine).log2() > 4.5,
        "{coarse:.2e} {fine:.2e}"
    );
}

#[test]
fn default_time_step_is_stable_for_the_least_stable_scheme() {
    for projection in [ProjectionKind::Equiangular, ProjectionKind::Equidistant] {
        let mesh = Arc::new(CubedSphereMesh::<f64>::from_config(MeshConfig {
            num_elem_per_face: 16,
            poly_order: 1,
            projection,
            ..MeshConfig::default()
        }));
        for alpha0 in [0.0, std::f64::consts::FRAC_PI_4] {
            let wind = SolidBodyRotation::new(alpha0, None);
            let equation = ScalarAdvection::solid_body(wind, Arc::new(CosineBells));
            let backend = CpuBackend::from_equation(Arc::clone(&mesh), &equation)
                .with_flux(NumericalFlux::Central);
            let config = SimulationConfig {
                periods: 5.0,
                ..SimulationConfig::default()
            };
            let out = run_lsrk45_simulation(&backend, &equation, &config).unwrap();
            let max = out.final_state.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            assert!(max < 2.0, "{projection:?} alpha0={alpha0}: max = {max:.2e}");
        }
    }
}
