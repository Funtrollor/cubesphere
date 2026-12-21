//! Checks the optimized kernel against a direct transcription of the discretization.

use std::f64::consts::FRAC_PI_4;
use std::sync::Arc;

use cubesphere_backend_cpu::CpuBackend;
use cubesphere_core::{CubedSphereMesh, EdgeSide, MeshConfig, ProjectionKind};
use cubesphere_equations::{NairLauritzenFlow, SolidBodyRotation, WindField};
use cubesphere_solver::{ComputeBackend, NumericalFlux, RK45_A, RK45_B, RK45_C};

/// Hides `separable()` and `descriptor()`, forcing the pointwise wind path.
struct Pointwise(NairLauritzenFlow);

impl WindField for Pointwise {
    fn name(&self) -> &'static str {
        "pointwise"
    }
    fn is_time_dependent(&self) -> bool {
        true
    }
    fn velocity_3d(&self, t: f64, lon: f64, lat: f64, xyz: [f64; 3], radius: f64) -> [f64; 3] {
        self.0.velocity_3d(t, lon, lat, xyz, radius)
    }
    fn max_physical_speed(&self, radius: f64) -> f64 {
        self.0.max_physical_speed(radius)
    }
    fn characteristic_period(&self, radius: f64) -> f64 {
        self.0.characteristic_period(radius)
    }
}

/// `-1/2 [div_h(phi u) + u . grad_h(phi) + phi div_h(u)] + SAT`, written node by node.
fn reference_rhs(
    mesh: &CubedSphereMesh<f64>,
    wind: &dyn WindField,
    flux: NumericalFlux,
    phi: &[f64],
    t: f64,
) -> Vec<f64> {
    let n = mesh.n_nodes_1d;
    let d = &mesh.reference.diff_matrix;
    let velocity: Vec<[f64; 3]> = (0..mesh.total_nodes)
        .map(|k| {
            let xyz = [mesh.xyz[0][k], mesh.xyz[1][k], mesh.xyz[2][k]];
            wind.velocity_3d(t, mesh.lon[k], mesh.lat[k], xyz, mesh.radius)
        })
        .collect();
    let mut u = vec![0.0; mesh.total_nodes];
    let mut v = vec![0.0; mesh.total_nodes];
    mesh.project_wind_3d(&velocity, &mut u, &mut v);

    let edge_node = |side: EdgeSide, m: usize| match side {
        EdgeSide::West => (0, m),
        EdgeSide::East => (n - 1, m),
        EdgeSide::South => (m, 0),
        EdgeSide::North => (m, n - 1),
    };

    let mut rhs = vec![0.0; mesh.total_nodes];
    for elem in 0..mesh.n_elems {
        for j in 0..n {
            for i in 0..n {
                let k = mesh.node_idx(elem, i, j);
                let (mut div_flux, mut grad, mut div_u) = (0.0, 0.0, 0.0);
                for m in 0..n {
                    let (a, b) = (mesh.node_idx(elem, m, j), mesh.node_idx(elem, i, m));
                    let (da, db) = (d[i * n + m], d[j * n + m]);
                    let (ga, gb) = (mesh.sqrt_g[a] * u[a], mesh.sqrt_g[b] * v[b]);
                    div_flux += da * ga * phi[a] + db * gb * phi[b];
                    grad += u[k] * da * phi[a] + v[k] * db * phi[b];
                    div_u += da * ga + db * gb;
                }
                let j_k = mesh.sqrt_g[k];
                rhs[k] = -0.5 * mesh.map_factor * (div_flux / j_k + grad + phi[k] * div_u / j_k);
            }
        }
        for side in EdgeSide::ALL {
            let nbr = mesh.neighbor(elem, side);
            for m in 0..n {
                let (i, j) = edge_node(side, m);
                let k = mesh.node_idx(elem, i, j);
                let (i, j) = edge_node(nbr.side(), if nbr.is_reversed() { n - 1 - m } else { m });
                let k_out = mesh.node_idx(nbr.nbr_elem as usize, i, j);
                let vn = match side {
                    EdgeSide::West => -u[k],
                    EdgeSide::East => u[k],
                    EdgeSide::South => -v[k],
                    EdgeSide::North => v[k],
                };
                let switch = 0.5 * (vn - flux.upwind_weight() * vn.abs());
                rhs[k] -= switch * (phi[k_out] - phi[k]) / mesh.weights_1d[0];
            }
        }
    }
    rhs
}

/// Discontinuous, deterministic field, so interface terms are exercised.
fn rough_field(len: usize) -> Vec<f64> {
    (0..len)
        .map(|k| ((k * 7919 % 10007) as f64 * 0.37).sin())
        .collect()
}

fn max_abs(v: impl Iterator<Item = f64>) -> f64 {
    v.fold(0.0, |m, x| m.max(x.abs()))
}

#[test]
fn test_rhs_matches_reference_for_every_kernel_specialization() {
    let winds: [Arc<dyn WindField>; 3] = [
        Arc::new(SolidBodyRotation::new(FRAC_PI_4, None)),
        Arc::new(NairLauritzenFlow::default()),
        Arc::new(Pointwise(NairLauritzenFlow::default())),
    ];
    let fluxes = [
        NumericalFlux::Upwind,
        NumericalFlux::Central,
        NumericalFlux::Blended(0.3),
    ];
    // Orders 1..=12 have fixed-size kernels, 20 and 35 use the two dynamic-size fallbacks.
    for p in (1..=13).chain([20, 35]) {
        let mesh = Arc::new(CubedSphereMesh::<f64>::from_config(MeshConfig {
            radius: 1.7,
            num_elem_per_face: if p > 13 { 1 } else { 2 },
            poly_order: p,
            projection: if p % 2 == 0 {
                ProjectionKind::Equiangular
            } else {
                ProjectionKind::Equidistant
            },
        }));
        let phi = rough_field(mesh.total_nodes);
        for wind in &winds {
            let flux = fluxes[p % 3];
            let backend = CpuBackend::new(Arc::clone(&mesh), Arc::clone(wind)).with_flux(flux);
            let mut rhs = vec![0.0; mesh.total_nodes];
            backend.compute_advection_rhs(&phi, &mut rhs, 0.83).unwrap();
            let expected = reference_rhs(&mesh, wind.as_ref(), flux, &phi, 0.83);
            let err = max_abs(rhs.iter().zip(&expected).map(|(a, b)| a - b));
            let scale = max_abs(expected.iter().copied());
            assert!(
                err < 1e-12 * scale,
                "p={p}, wind={}, {flux}: {err:.3e} vs scale {scale:.3e}",
                wind.name()
            );
        }
    }
}

#[test]
fn test_fused_step_matches_separate_rhs_and_update() {
    // K = 3 runs on the calling thread, K = 12 on the thread pool.
    for k in [3, 12] {
        let mesh = Arc::new(CubedSphereMesh::<f64>::from_config(MeshConfig {
            radius: 1.0,
            num_elem_per_face: k,
            poly_order: 4,
            projection: ProjectionKind::Equiangular,
        }));
        let backend = CpuBackend::new(Arc::clone(&mesh), Arc::new(NairLauritzenFlow::default()));
        let (t0, dt) = (0.4, 1e-3);
        let zeros = vec![0.0; mesh.total_nodes];

        let mut u = rough_field(mesh.total_nodes);
        let (mut du, mut rhs) = (zeros.clone(), zeros.clone());
        let mut u_ref = u.clone();
        let (mut du_ref, mut rhs_ref) = (zeros.clone(), zeros);
        for step in 0..3 {
            let t = t0 + step as f64 * dt;
            backend
                .lsrk45_step(&mut u, &mut du, &mut rhs, t, dt)
                .unwrap();
            for s in 0..5 {
                backend
                    .compute_advection_rhs(&u_ref, &mut rhs_ref, t + RK45_C[s] * dt)
                    .unwrap();
                backend
                    .lsrk_stage_update(&mut u_ref, &mut du_ref, &rhs_ref, RK45_A[s], RK45_B[s], dt)
                    .unwrap();
            }
        }
        let err = max_abs(u.iter().zip(&u_ref).map(|(a, b)| a - b));
        assert!(err < 1e-13, "K={k}: fused step differs by {err:.3e}");
    }
}

#[test]
fn test_batched_steps_match_single_steps_bit_for_bit() {
    let mesh = Arc::new(CubedSphereMesh::<f64>::from_config(MeshConfig {
        radius: 1.0,
        num_elem_per_face: 6,
        poly_order: 4,
        projection: ProjectionKind::Equiangular,
    }));
    let backend = CpuBackend::new(Arc::clone(&mesh), Arc::new(NairLauritzenFlow::default()));
    let initial = rough_field(mesh.total_nodes);
    for (n_steps, bounds) in [(1, None), (40, None), (41, Some((-0.3, 0.4)))] {
        let mut t = 0.2;
        let steps: Vec<(f64, f64)> = (0..n_steps)
            .map(|s| {
                let dt = 1e-3 * (1.0 + 0.01 * s as f64);
                t += dt;
                (t - dt, dt)
            })
            .collect();
        let zeros = vec![0.0; mesh.total_nodes];

        let (mut u, mut du, mut rhs) = (initial.clone(), zeros.clone(), zeros.clone());
        backend
            .lsrk45_steps(&mut u, &mut du, &mut rhs, &steps, bounds)
            .unwrap();

        let (mut u_ref, mut du, mut rhs) = (initial.clone(), zeros.clone(), zeros);
        for &(t, dt) in &steps {
            backend
                .lsrk45_step(&mut u_ref, &mut du, &mut rhs, t, dt)
                .unwrap();
            if let Some(bounds) = bounds {
                backend.limit(&mut u_ref, bounds).unwrap();
            }
        }
        assert_ne!(u, initial);
        assert_eq!(u, u_ref, "{n_steps} steps, bounds {bounds:?}");
    }
}
