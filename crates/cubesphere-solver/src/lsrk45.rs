//! Five-stage fourth-order low-storage Runge-Kutta integration and angular CFL estimates.
use std::error::Error;
use std::fmt;
use std::time::{Duration, Instant};

use cubesphere_core::{CubedSphereMesh, FloatScalar};
use cubesphere_equations::{Equation, ScalarAdvection};
use serde::{Deserialize, Serialize};

use crate::backend::ComputeBackend;
use crate::limiter::Limiter;

/// Carpenter & Kennedy (1994) 5-stage, 4th-order Low-Storage Runge-Kutta (2N-storage) coefficients.
/// Residual multipliers `du = A[stage] * du + dt * rhs`, in stage order 0 through 4.
pub const RK45_A: [f64; 5] = [
    0.0,
    -567301805773.0 / 1357537059087.0,
    -2404267990393.0 / 2016746695238.0,
    -3550918686646.0 / 2091501179385.0,
    -1275806237668.0 / 842570457699.0,
];

/// Solution-update multipliers `u += B[stage] * du` for Carpenter-Kennedy LSRK45.
/// Dimensionless `f64` coefficients in stage order 0 through 4.
pub const RK45_B: [f64; 5] = [
    1432997174477.0 / 9575080441755.0,
    5161836677717.0 / 13612068292357.0,
    1720146321549.0 / 2090206949498.0,
    3134564353537.0 / 4481467310338.0,
    2277821191437.0 / 14882151754819.0,
];

/// Dimensionless RHS evaluation offsets `t_stage = t + C[stage] * dt` for LSRK45.
/// Stored in `f64` in stage order 0 through 4, beginning at zero.
pub const RK45_C: [f64; 5] = [
    0.0,
    1432997174477.0 / 9575080441755.0,
    2526269341429.0 / 6820363962896.0,
    2006345519317.0 / 3224310063776.0,
    2802321613138.0 / 2924317926251.0,
];

/// Default CFL factor. In solid-body, deformational and divergent winds with either projection,
/// orders `p >= 2` were stable up to at least 2.5, and the worst case (`p = 1` with the central
/// flux) up to 1.5. Time-stepping errors grow like `cfl^4` and only matter when they reach the
/// spatial error, so lower the factor for runs that aim at round-off accuracy.
pub const DEFAULT_CFL: f64 = 1.25;

/// Time integration configuration.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SimulationConfig {
    /// CFL factor of [`compute_cfl_dt`]; [`DEFAULT_CFL`] by default.
    pub cfl: f64,
    /// Number of characteristic periods to simulate when `t_final` is `None`.
    pub periods: f64,
    /// Optional final physical time, using the same time unit as the equation's wind.
    pub t_final: Option<f64>,
    /// Number `N` of output intervals. `N > 0` records `N + 1` frames: the initial state, the first
    /// step at or after each multiple of `t_final / N`, and the final state. Runs with fewer than
    /// `N` steps record every step; zero disables output.
    pub save_frames: usize,
    /// Limiter applied after every step; [`Limiter::None`] by default.
    #[serde(default)]
    pub limiter: Limiter,
}

impl Default for SimulationConfig {
    fn default() -> Self {
        Self {
            cfl: DEFAULT_CFL,
            periods: 1.0,
            t_final: None,
            save_frames: 0,
            limiter: Limiter::None,
        }
    }
}

/// Captured solution snapshot at a given step/time.
#[derive(Debug, Clone)]
pub struct Snapshot<T: FloatScalar> {
    /// Number of completed full time steps; zero denotes the initial condition.
    pub step: usize,
    /// Physical time of this frame, in the wind model's time unit.
    pub time: f64,
    /// Downloaded nodal scalar values in mesh order `[elem][j][i]`.
    pub phi: Vec<T>,
}

/// Reasons a simulation can stop without a usable result.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum SimulationError<E> {
    /// A setting is outside its valid range; the message names it.
    InvalidConfig(String),
    /// The solution became NaN or infinite, usually because the time step is unstable.
    /// Reported at the first check that sees it, which may be up to
    /// [`DIVERGENCE_CHECK_INTERVAL`] steps after the first bad value.
    Diverged {
        /// Completed steps at detection.
        step: usize,
        /// Physical time at detection.
        time: f64,
    },
    /// The compute backend failed.
    Backend(E),
}

impl<E> From<E> for SimulationError<E> {
    fn from(err: E) -> Self {
        Self::Backend(err)
    }
}

impl<E: fmt::Display> fmt::Display for SimulationError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid simulation config: {msg}"),
            Self::Diverged { step, time } => write!(
                f,
                "solution is no longer finite at step {step} (t = {time:.6e}); try a smaller CFL number or time step"
            ),
            Self::Backend(err) => write!(f, "compute backend failed: {err}"),
        }
    }
}

impl<E: Error + 'static> Error for SimulationError<E> {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Backend(err) => Some(err),
            _ => None,
        }
    }
}

/// The driver checks the solution for NaN and infinity every this many steps and at the end.
pub const DIVERGENCE_CHECK_INTERVAL: usize = 100;

/// Result returned by running a simulation through LSRK45.
#[derive(Debug, Clone)]
pub struct SimulationOutput<T: FloatScalar> {
    /// Nominal physical step after capping at the requested final time; the last step may be shorter.
    /// Zero for a zero-duration simulation.
    pub dt: f64,
    /// Number of completed full LSRK45 steps, each comprising five stages.
    pub steps: usize,
    /// Reached physical time from compensated accumulation, in the wind model's time unit.
    pub t_final: f64,
    /// Wall-clock seconds for stepping and buffer downloads, excluding time spent in an observer.
    pub elapsed_secs: f64,
    /// Sampled maximum `|u^alpha| + |u^beta|` in radians per time unit; zero for zero duration.
    pub max_contra_speed: f64,
    /// Initial scalar field evaluated on the host in mesh order `[elem][j][i]`.
    pub initial: Vec<T>,
    /// Final scalar field downloaded to the host in mesh order `[elem][j][i]`.
    pub final_state: Vec<T>,
    /// Saved frames including endpoints when enabled; empty if saving is disabled or duration is zero.
    pub snapshots: Vec<Snapshot<T>>,
}

/// Computes the maximum contravariant angular speed `max(|u^alpha| + |u^beta|)` across all nodes.
///
/// Angular rates are radians per wind-model time unit, including the mesh's radius scaling.
/// Steady winds are evaluated at zero; time-dependent winds at 0, 1/4, 1/2, 3/4, and one
/// characteristic period. This sampled estimate need not bound every intervening time.
pub fn compute_max_contravariant_speed<T: FloatScalar>(
    mesh: &CubedSphereMesh<T>,
    equation: &ScalarAdvection,
) -> f64 {
    let r = mesh.config.radius;
    let period = equation.wind().characteristic_period(r);
    let sample_times: &[f64] = if equation.is_time_dependent() {
        &[0.0, 0.25 * period, 0.5 * period, 0.75 * period, period]
    } else {
        &[0.0]
    };

    let mut u = vec![T::ZERO; mesh.total_nodes];
    let mut v = vec![T::ZERO; mesh.total_nodes];
    let mut max_speed = 0.0_f64;

    for &t in sample_times {
        equation.evaluate_contravariant_wind(mesh, t, &mut u, &mut v);
        for idx in 0..mesh.total_nodes {
            let s = u[idx].to_f64().abs() + v[idx].to_f64().abs();
            if s > max_speed {
                max_speed = s;
            }
        }
    }
    max_speed
}

/// Multi-element Spectral Element CFL time step:
/// `dt = CFL * pi / (2 * K * p^2 * nu_max)`.
/// `nu_max` is `max_contra_speed` in radians/time; returns `fallback_dt` unchanged if it is `<= 1e-30`.
/// Inputs are not otherwise validated; `K` and `p` come from the mesh.
pub fn compute_cfl_dt<T: FloatScalar>(
    mesh: &CubedSphereMesh<T>,
    max_contra_speed: f64,
    cfl: f64,
    fallback_dt: f64,
) -> f64 {
    if max_contra_speed <= 1e-30 {
        return fallback_dt;
    }
    let k = mesh.num_elem_per_face as f64;
    let p = mesh.reference.order as f64;
    cfl * std::f64::consts::PI / (2.0 * k * p * p * max_contra_speed)
}

#[inline]
fn neumaier_add(sum: &mut f64, comp: &mut f64, delta: f64) {
    let next = *sum + delta;
    if sum.abs() >= delta.abs() {
        *comp += (*sum - next) + delta;
    } else {
        *comp += (delta - next) + *sum;
    }
    *sum = next;
}

/// Checks the settings shared by all drivers and returns the final time.
fn validated_t_final<E>(
    config: &SimulationConfig,
    fixed_dt: Option<f64>,
    period: f64,
) -> Result<f64, SimulationError<E>> {
    let t_final = config.t_final.unwrap_or(config.periods * period);
    if !(t_final.is_finite() && t_final >= 0.0) {
        return Err(SimulationError::InvalidConfig(format!(
            "final time must be finite and non-negative, got {t_final}"
        )));
    }
    let (name, value) = match fixed_dt {
        Some(dt) => ("time step", dt),
        None => ("CFL number", config.cfl),
    };
    if !(value.is_finite() && value > 0.0) {
        return Err(SimulationError::InvalidConfig(format!(
            "{name} must be finite and positive, got {value}"
        )));
    }
    Ok(t_final)
}

/// Integrates `equation` with LSRK45 and hands each output frame to `observer` as it is produced,
/// so long time series need not fit in memory.
///
/// Frames follow [`SimulationConfig::save_frames`]; the returned `snapshots` is empty.
/// `fixed_dt` overrides the CFL-based step. Time starts at zero, uses the wind model's units, and
/// the last step is shortened to hit the target. The backend must evaluate the RHS of `equation`.
/// # Errors
/// Returns [`SimulationError`] for invalid settings, a non-finite solution, or a backend failure.
pub fn run_lsrk45_observed<T, B>(
    backend: &B,
    equation: &ScalarAdvection,
    config: &SimulationConfig,
    fixed_dt: Option<f64>,
    mut observer: impl FnMut(Snapshot<T>),
) -> Result<SimulationOutput<T>, SimulationError<B::Error>>
where
    T: FloatScalar,
    B: ComputeBackend<T>,
{
    let mesh = backend.mesh();
    let period = equation.wind().characteristic_period(mesh.config.radius);
    let t_final = validated_t_final(config, fixed_dt, period)?;

    let initial = equation.evaluate_initial(mesh);
    if t_final == 0.0 {
        return Ok(SimulationOutput {
            dt: 0.0,
            steps: 0,
            t_final: 0.0,
            elapsed_secs: 0.0,
            max_contra_speed: 0.0,
            initial: initial.clone(),
            final_state: initial,
            snapshots: Vec::new(),
        });
    }

    let max_contra_speed = compute_max_contravariant_speed(mesh, equation);
    let step_dt = fixed_dt
        .unwrap_or_else(|| compute_cfl_dt(mesh, max_contra_speed, config.cfl, t_final))
        .min(t_final);

    let bounds = config.limiter.bounds(&initial);
    let mut u = backend.upload(&initial)?;
    let mut du = backend.allocate_zeros(mesh.total_nodes)?;
    let mut rhs = backend.allocate_zeros(mesh.total_nodes)?;

    let frame_interval = t_final / config.save_frames as f64;
    let mut next_frame = 1usize;
    if config.save_frames > 0 {
        observer(Snapshot {
            step: 0,
            time: 0.0,
            phi: initial.clone(),
        });
    }

    let start = Instant::now();
    let mut observer_time = Duration::ZERO;
    let tol = 1e-12 * t_final;
    let mut t_sum = 0.0_f64;
    let mut t_comp = 0.0_f64;
    let mut step = 0usize;

    let mut batch = Vec::with_capacity(DIVERGENCE_CHECK_INTERVAL);

    while t_sum + t_comp < t_final - tol {
        // Collect steps up to the next one that needs the solution, then take them in one call.
        let mut frame_due = false;
        batch.clear();
        loop {
            let current_time = t_sum + t_comp;
            let dt_actual = if current_time + step_dt >= t_final - tol {
                (t_final - t_sum) - t_comp
            } else {
                step_dt
            };
            batch.push((current_time, dt_actual));
            neumaier_add(&mut t_sum, &mut t_comp, dt_actual);
            step += 1;

            let time = t_sum + t_comp;
            let finished = time >= t_final - tol;
            if next_frame < config.save_frames && !finished {
                frame_due = time >= next_frame as f64 * frame_interval - tol;
            }
            if finished || frame_due || step.is_multiple_of(DIVERGENCE_CHECK_INTERVAL) {
                break;
            }
        }
        backend.lsrk45_steps(&mut u, &mut du, &mut rhs, &batch, bounds)?;

        let time = t_sum + t_comp;
        if step.is_multiple_of(DIVERGENCE_CHECK_INTERVAL) && !backend.is_finite(&u)? {
            return Err(SimulationError::Diverged { step, time });
        }
        if frame_due {
            let phi = backend.download(&u)?;
            let observer_start = Instant::now();
            observer(Snapshot { step, time, phi });
            observer_time += observer_start.elapsed();
            while next_frame as f64 * frame_interval - tol <= time {
                next_frame += 1;
            }
        }
    }

    let final_state = backend.download(&u)?;
    let elapsed_secs = (start.elapsed() - observer_time).as_secs_f64();
    let final_time = t_sum + t_comp;
    if !final_state.iter().all(|v| v.to_f64().is_finite()) {
        return Err(SimulationError::Diverged {
            step,
            time: final_time,
        });
    }

    if config.save_frames > 0 {
        observer(Snapshot {
            step,
            time: final_time,
            phi: final_state.clone(),
        });
    }

    Ok(SimulationOutput {
        dt: step_dt,
        steps: step,
        t_final: final_time,
        elapsed_secs,
        max_contra_speed,
        initial,
        final_state,
        snapshots: Vec::new(),
    })
}

/// [`run_lsrk45_observed`] with every frame collected into [`SimulationOutput::snapshots`].
/// # Errors
/// Same as [`run_lsrk45_observed`].
pub fn run_lsrk45_with_dt<T, B>(
    backend: &B,
    equation: &ScalarAdvection,
    config: &SimulationConfig,
    fixed_dt: Option<f64>,
) -> Result<SimulationOutput<T>, SimulationError<B::Error>>
where
    T: FloatScalar,
    B: ComputeBackend<T>,
{
    let mut snapshots = Vec::new();
    let mut output = run_lsrk45_observed(backend, equation, config, fixed_dt, |frame| {
        snapshots.push(frame);
    })?;
    output.snapshots = snapshots;
    Ok(output)
}

/// [`run_lsrk45_with_dt`] with a CFL-selected time step.
/// # Errors
/// Same as [`run_lsrk45_observed`].
pub fn run_lsrk45_simulation<T, B>(
    backend: &B,
    equation: &ScalarAdvection,
    config: &SimulationConfig,
) -> Result<SimulationOutput<T>, SimulationError<B::Error>>
where
    T: FloatScalar,
    B: ComputeBackend<T>,
{
    run_lsrk45_with_dt(backend, equation, config, None)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_PI_4;
    use std::sync::Arc;

    use super::*;
    use cubesphere_core::{MeshConfig, ProjectionKind};
    use cubesphere_equations::{GaussianBell, SolidBodyRotation};

    #[test]
    fn test_cfl_dt_is_radius_invariant_for_unit_period_flow() {
        let eq = ScalarAdvection::solid_body(
            SolidBodyRotation::new(FRAC_PI_4, None),
            Arc::new(GaussianBell::default()),
        );
        let radii = [1.0, 2.5, 6_371_000.0];
        let mut dts = Vec::new();
        let mut speeds = Vec::new();

        for &radius in &radii {
            let mesh = CubedSphereMesh::<f64>::from_config(MeshConfig {
                radius,
                num_elem_per_face: 3,
                poly_order: 4,
                projection: ProjectionKind::Equiangular,
            });
            let nu = compute_max_contravariant_speed(&mesh, &eq);
            let dt = compute_cfl_dt(&mesh, nu, 0.5, 1.0);
            speeds.push(nu);
            dts.push(dt);
        }

        for i in 1..radii.len() {
            assert!(
                (speeds[i] - speeds[0]).abs() / speeds[0] < 1e-13,
                "max contravariant angular speed varied with R: {} vs {}",
                speeds[0],
                speeds[i]
            );
            assert!(
                (dts[i] - dts[0]).abs() / dts[0] < 1e-13,
                "CFL dt varied with R: {} vs {}",
                dts[0],
                dts[i]
            );
        }
    }

    #[test]
    fn test_cfl_fallback_and_rk45_stages_monotonic() {
        let mesh = CubedSphereMesh::<f64>::from_config(MeshConfig::default());
        assert_eq!(compute_cfl_dt(&mesh, 0.0, 0.5, 0.25), 0.25);
        assert_eq!(RK45_C[0], 0.0);
        for i in 1..RK45_C.len() {
            assert!(RK45_C[i] > RK45_C[i - 1] && RK45_C[i] < 1.0);
        }
    }

    #[test]
    fn test_neumaier_time_accumulation_zero_drift() {
        for &(t_final, step_dt, expected_steps) in &[
            (1.0_f64, 1.0_f64 / 24_576.0, 24_576_usize),
            (1.0_f64, 8.0e-5_f64, 12_500_usize),
        ] {
            let tol = 1e-12 * t_final;
            let mut t_sum = 0.0;
            let mut t_comp = 0.0;
            let mut steps = 0usize;
            let mut last_dt = 0.0;

            while t_sum + t_comp < t_final - tol {
                let current_time = t_sum + t_comp;
                let dt_actual = if current_time + step_dt >= t_final - tol {
                    (t_final - t_sum) - t_comp
                } else {
                    step_dt
                };
                last_dt = dt_actual;
                neumaier_add(&mut t_sum, &mut t_comp, dt_actual);
                steps += 1;
            }

            assert_eq!(steps, expected_steps, "step_dt={step_dt}");
            assert!(
                ((t_sum + t_comp) - t_final).abs() < 1e-15,
                "step_dt={step_dt}: final time drift={:.3e}",
                ((t_sum + t_comp) - t_final).abs()
            );
            assert!(
                (last_dt - step_dt).abs() < 1e-15,
                "step_dt={step_dt}: final step perturbed by {:.3e}",
                (last_dt - step_dt).abs()
            );
        }
    }

    /// Minimal backend for `d(phi)/dt = lambda phi`, to exercise the driver alone.
    struct Growth {
        mesh: CubedSphereMesh<f64>,
        lambda: f64,
    }

    impl ComputeBackend<f64> for Growth {
        type Buffer = Vec<f64>;
        type Error = std::convert::Infallible;

        fn name(&self) -> &'static str {
            "growth"
        }
        fn mesh(&self) -> &CubedSphereMesh<f64> {
            &self.mesh
        }
        fn allocate_zeros(&self, len: usize) -> Result<Vec<f64>, Self::Error> {
            Ok(vec![0.0; len])
        }
        fn upload(&self, data: &[f64]) -> Result<Vec<f64>, Self::Error> {
            Ok(data.to_vec())
        }
        fn download(&self, buf: &Vec<f64>) -> Result<Vec<f64>, Self::Error> {
            Ok(buf.clone())
        }
        fn compute_advection_rhs(
            &self,
            state: &Vec<f64>,
            rhs: &mut Vec<f64>,
            _t: f64,
        ) -> Result<(), Self::Error> {
            for (r, s) in rhs.iter_mut().zip(state) {
                *r = self.lambda * s;
            }
            Ok(())
        }
        fn lsrk_stage_update(
            &self,
            u: &mut Vec<f64>,
            du: &mut Vec<f64>,
            rhs: &Vec<f64>,
            rk_a: f64,
            rk_b: f64,
            dt: f64,
        ) -> Result<(), Self::Error> {
            for ((u, du), r) in u.iter_mut().zip(du).zip(rhs) {
                *du = rk_a * *du + dt * r;
                *u += rk_b * *du;
            }
            Ok(())
        }
    }

    fn growth(lambda: f64) -> (Growth, ScalarAdvection) {
        let mesh = CubedSphereMesh::<f64>::from_config(MeshConfig {
            num_elem_per_face: 1,
            poly_order: 1,
            ..MeshConfig::default()
        });
        let eq = ScalarAdvection::solid_body(
            SolidBodyRotation::default(),
            Arc::new(GaussianBell::default()),
        );
        (Growth { mesh, lambda }, eq)
    }

    #[test]
    fn test_default_backend_limit_matches_element_limiter() {
        let (backend, _) = growth(1.0);
        let nn = backend.mesh.n_nodes_elem;
        let field: Vec<f64> = (0..backend.mesh.total_nodes)
            .map(|k| 0.4 + (k as f64).sin())
            .collect();
        let bounds = (0.0, 1.0);
        let mut expected = field.clone();
        for (elem, values) in expected.chunks_exact_mut(nn).enumerate() {
            crate::limiter::limit_element(&backend.mesh, elem, values, bounds);
        }
        let mut limited = field.clone();
        backend.limit(&mut limited, bounds).unwrap();
        assert_ne!(limited, field);
        assert_eq!(limited, expected);
    }

    #[test]
    fn test_invalid_settings_are_reported() {
        let (backend, eq) = growth(0.0);
        let base = SimulationConfig::default();
        let bad_configs = [
            SimulationConfig { cfl: 0.0, ..base },
            SimulationConfig { cfl: -0.5, ..base },
            SimulationConfig {
                cfl: f64::NAN,
                ..base
            },
            SimulationConfig {
                periods: -1.0,
                ..base
            },
            SimulationConfig {
                t_final: Some(f64::INFINITY),
                ..base
            },
        ];
        for config in &bad_configs {
            let err = run_lsrk45_simulation(&backend, &eq, config).unwrap_err();
            assert!(
                matches!(err, SimulationError::InvalidConfig(_)),
                "{config:?}"
            );
        }
        for dt in [0.0, -1e-3, f64::NAN] {
            let err = run_lsrk45_with_dt(&backend, &eq, &base, Some(dt)).unwrap_err();
            assert!(matches!(err, SimulationError::InvalidConfig(_)), "dt={dt}");
        }
    }

    #[test]
    fn test_blow_up_stops_early() {
        let (backend, eq) = growth(1e6);
        let err = run_lsrk45_with_dt(&backend, &eq, &SimulationConfig::default(), Some(1e-4));
        let Err(SimulationError::Diverged { step, .. }) = err else {
            panic!("expected divergence, got {err:?}");
        };
        assert_eq!(step, DIVERGENCE_CHECK_INTERVAL);
    }

    #[test]
    fn test_frame_schedule_and_time_scale_independence() {
        let (backend, eq) = growth(0.0);
        // The absolute size of the time unit must not matter, including very short runs.
        for t_final in [1.0, 1e-14, 1e9] {
            for (steps, frames, expected) in [(100, 7, 8), (10, 10, 11), (4, 10, 5), (50, 0, 0)] {
                let config = SimulationConfig {
                    t_final: Some(t_final),
                    save_frames: frames,
                    ..SimulationConfig::default()
                };
                let dt = t_final / steps as f64;
                let out = run_lsrk45_with_dt(&backend, &eq, &config, Some(dt)).unwrap();
                let label = format!("t_final={t_final:e} steps={steps} frames={frames}");
                assert_eq!(out.steps, steps, "{label}");
                assert_eq!(out.snapshots.len(), expected, "{label}");
                for (k, frame) in out.snapshots.iter().enumerate() {
                    if frames <= steps {
                        let target = k as f64 * t_final / frames as f64;
                        let late = frame.time - target;
                        assert!(late > -1e-9 * t_final && late < dt, "{label} frame {k}");
                    }
                }
            }
        }
    }
}
