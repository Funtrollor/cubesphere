#![warn(missing_docs)]
//! High-order cubed-sphere spectral element solver for transport on the sphere.
//!
//! This crate re-exports the workspace libraries, so one dependency is enough:
//!
//! | module | contents |
//! | --- | --- |
//! | [`core`] | LGL basis, projections, [`core::CubedSphereMesh`] |
//! | [`equations`] | scalar advection, wind fields, initial fields |
//! | [`solver`] | backend trait, numerical fluxes, LSRK45 driver |
//! | [`cpu`] | the multi-core CPU backend |
//! | [`io`] | error norms, VTK, CSV and JSON output |
//!
//! [`prelude`] has the types most programs need.
//!
//! # Example
//!
//! One revolution of a Gaussian bell over the cube corners:
//!
//! ```rust
//! use std::sync::Arc;
//! use cubesphere::prelude::*;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mesh = Arc::new(CubedSphereMesh::<f64>::from_config(MeshConfig {
//!     num_elem_per_face: 4,
//!     poly_order: 5,
//!     ..MeshConfig::default()
//! }));
//! let equation = ScalarAdvection::solid_body(
//!     SolidBodyRotation::default(),
//!     Arc::new(GaussianBell::default()),
//! );
//! let backend = CpuBackend::from_equation(Arc::clone(&mesh), &equation);
//! let out = run_lsrk45_simulation(&backend, &equation, &SimulationConfig::default())?;
//!
//! let exact = equation.evaluate_exact(&mesh, out.t_final);
//! let m = compute_diagnostics(&mesh, &out.initial, &out.final_state, exact.as_deref());
//! assert!(m.l2_rel < 2e-3);
//! assert!(m.mass_rel_err < 1e-13);
//! # Ok(())
//! # }
//! ```
//!
//! # A custom wind field
//!
//! Implement [`equations::WindField`]; the velocity is a tangential 3-D Cartesian vector:
//!
//! ```rust
//! use std::sync::Arc;
//! use cubesphere::prelude::*;
//!
//! /// Rotation about the z axis whose speed oscillates in time.
//! struct Pulsing;
//!
//! impl WindField for Pulsing {
//!     fn name(&self) -> &'static str { "pulsing" }
//!     fn is_time_dependent(&self) -> bool { true }
//!     fn velocity_3d(&self, t: f64, _lon: f64, _lat: f64, [x, y, _]: [f64; 3], _r: f64) -> [f64; 3] {
//!         let rate = t.cos();
//!         [-rate * y, rate * x, 0.0]
//!     }
//!     fn max_physical_speed(&self, radius: f64) -> f64 { radius }
//!     fn characteristic_period(&self, _radius: f64) -> f64 { std::f64::consts::TAU }
//! }
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mesh = Arc::new(CubedSphereMesh::<f64>::from_config(MeshConfig {
//!     num_elem_per_face: 3,
//!     poly_order: 6,
//!     ..MeshConfig::default()
//! }));
//! // The net rotation over one period is zero, so the bell returns to its start.
//! let equation = ScalarAdvection::new(Arc::new(Pulsing), Arc::new(GaussianBell::default()));
//! let backend = CpuBackend::from_equation(Arc::clone(&mesh), &equation);
//! let out = run_lsrk45_simulation(&backend, &equation, &SimulationConfig::default())?;
//! let m = compute_diagnostics(&mesh, &out.initial, &out.final_state, Some(&out.initial));
//! assert!(m.l2_rel < 2e-3);
//! # Ok(())
//! # }
//! ```
//!
//! For time-dependent winds that are sums of steady patterns with time-varying weights, also
//! implement [`equations::SeparableWind`]; the CPU backend then runs several times faster.

pub use cubesphere_backend_cpu as cpu;
pub use cubesphere_core as core;
pub use cubesphere_equations as equations;
pub use cubesphere_io as io;
pub use cubesphere_solver as solver;

/// The types and functions most programs need: `use cubesphere::prelude::*;`.
pub mod prelude {
    pub use cubesphere_backend_cpu::CpuBackend;
    pub use cubesphere_core::{CubedSphereMesh, FloatScalar, MeshConfig, ProjectionKind};
    pub use cubesphere_equations::{
        ConstantField, CosineBell, GaussianBell, NairLauritzenFlow, ScalarAdvection, ScalarField,
        SeparableWind, SlottedCylinders, SolidBodyRotation, TwinGaussianBells, WindField,
    };
    pub use cubesphere_io::{
        compute_diagnostics, compute_energy, write_vtu, ErrorMetrics, PvdSeries,
    };
    pub use cubesphere_solver::{
        run_lsrk45_observed, run_lsrk45_simulation, run_lsrk45_with_dt, ComputeBackend, Limiter,
        NumericalFlux, SimulationConfig, SimulationError, SimulationOutput, Snapshot,
    };
}
