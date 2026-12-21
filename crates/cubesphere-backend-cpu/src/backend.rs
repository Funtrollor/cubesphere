//! Rayon-parallel CPU implementation of [`cubesphere_solver::ComputeBackend`].

use std::convert::Infallible;
use std::marker::PhantomData;
use std::ops::Range;
use std::slice;
use std::sync::Arc;

use rayon::prelude::*;

use cubesphere_core::{dot3, CubedSphereMesh, EdgeSide, FloatScalar};
use cubesphere_equations::{ScalarAdvection, WindField};
use cubesphere_solver::{limit_element, ComputeBackend, NumericalFlux, RK45_A, RK45_B, RK45_C};

use crate::kernel::{
    add_scaled, element_rhs, stage_update, ElementInput, Operators, Simd, Work, MAX_NODES_1D,
};
use crate::team::{max_threads, run_sweeps};

// Scheduling, in units of `nodes * (p + 1)`, which is proportional to the cost of an RHS; 1,000 units
// take about a microsecond. Tuned on a 12-core / 24-thread Ryzen 9 9900X under Windows and WSL2.

/// Work per sweep that makes one more thread worthwhile.
const WORK_PER_THREAD: usize = 1_000;

/// Batches of sweeps with less total work than this run on the calling thread, because gathering the
/// other threads would take longer.
const MIN_PARALLEL_WORK: usize = 100_000;

/// Preferred work per block, as long as every thread gets one.
const WORK_PER_BLOCK: usize = 2_000;

/// Upper limit on the blocks per thread; more than one balances the load on large meshes.
const MAX_BLOCKS_PER_THREAD: usize = 8;

/// Task granularity of the simple nodewise loops.
const MIN_NODES_PER_TASK: usize = 1024;

/// Highest polynomial order [`CpuBackend`] supports.
pub const MAX_ORDER: usize = MAX_NODES_1D - 1;

/// Per-element wind data, stored element by element so one RHS evaluation reads a single stream.
enum WindData<T> {
    /// `[G^a | G^b | 1/J | divergence]` per element.
    Steady(Vec<T>),
    /// `[1/J | G^a_0 | G^b_0 | G^a_1 | ...]` per element, recombined with `n_modes` coefficients.
    Separable { data: Vec<T>, n_modes: usize },
    /// `1/J` only; the wind is evaluated at every node and stage.
    General { inv_j: Vec<T> },
}

/// Per-task scratch memory, so RHS evaluations do not allocate per element.
struct Scratch<T: FloatScalar> {
    work: Work<T>,
    g_a: Vec<T>,
    g_b: Vec<T>,
    q_out: Vec<T>,
    rhs: Vec<T>,
}

impl<T: FloatScalar> Scratch<T> {
    fn new(n: usize) -> Self {
        Self {
            work: Work::new(n),
            g_a: vec![T::ZERO; n * n],
            g_b: vec![T::ZERO; n * n],
            q_out: vec![T::ZERO; 4 * n],
            rhs: vec![T::ZERO; n * n],
        }
    }
}

/// High-performance pure-Rust CPU backend using Rayon across spectral elements.
///
/// Key optimizations:
/// - The element kernel is specialized on the polynomial order and, on x86-64, uses AVX2 + FMA when
///   the CPU has them (detected at run time). Results may therefore differ between machines at
///   round-off level.
/// - Each Runge-Kutta stage is one sweep that fuses the RHS, both register updates and the limiter.
/// - The threads stay active for a whole [`ComputeBackend::lsrk45_steps`] batch instead of being
///   woken for every stage, so prefer it over repeated [`ComputeBackend::lsrk45_step`] calls.
/// - Steady winds are projected once. Time-dependent winds with a
///   [`cubesphere_equations::SeparableWind`] decomposition only recombine precomputed modes; other
///   winds are evaluated in `f64` at every node and stage.
///
/// The interface coupling defaults to the upwind flux; use [`CpuBackend::with_flux`]
/// to select central or blended alpha-fluxes.
pub struct CpuBackend<T: FloatScalar> {
    mesh: Arc<CubedSphereMesh<T>>,
    wind: Arc<dyn WindField>,
    wind_data: WindData<T>,
    op: Operators<T>,
    /// Global node index across each edge node, `4 * n` per element in `EdgeSide` order.
    outer_nodes: Vec<u32>,
    flux: NumericalFlux,
    simd: Simd,
}

impl<T: FloatScalar> CpuBackend<T> {
    /// Creates a CPU backend for `mesh` and `wind` using [`NumericalFlux::Upwind`].
    ///
    /// Steady winds (`!wind.is_time_dependent()`) are sampled at `t = 0`.
    /// # Panics
    /// Panics if the mesh has more than `u32::MAX` nodes or a polynomial order above [`MAX_ORDER`].
    pub fn new(mesh: Arc<CubedSphereMesh<T>>, wind: Arc<dyn WindField>) -> Self {
        let n = mesh.n_nodes_1d;
        assert!(
            n <= MAX_NODES_1D,
            "CpuBackend supports polynomial orders up to {MAX_ORDER}"
        );
        let flux = NumericalFlux::default();
        let d = mesh.reference.diff_matrix.clone();
        let op = Operators {
            n,
            d_transposed: (0..n * n).map(|k| d[(k % n) * n + k / n]).collect(),
            d,
            half_map: T::HALF * mesh.map_factor,
            inv_w_edge: T::ONE / mesh.weights_1d[0],
            upwind_weight: T::from_f64(flux.upwind_weight()),
        };
        Self {
            wind_data: build_wind_data(&mesh, wind.as_ref(), &op),
            outer_nodes: build_outer_nodes(&mesh),
            mesh,
            wind,
            op,
            flux,
            simd: Simd::detect(),
        }
    }

    /// Creates a CPU backend from `mesh` and the wind field of `equation` using the default upwind flux.
    pub fn from_equation(mesh: Arc<CubedSphereMesh<T>>, equation: &ScalarAdvection) -> Self {
        Self::new(mesh, equation.wind_arc())
    }

    /// Selects the interface numerical flux used by the SAT penalty.
    pub fn with_flux(mut self, flux: NumericalFlux) -> Self {
        self.flux = flux;
        self.op.upwind_weight = T::from_f64(flux.upwind_weight());
        self
    }

    /// Returns the active interface [`NumericalFlux`] used in the SBP-SAT penalty.
    pub fn flux(&self) -> NumericalFlux {
        self.flux
    }

    /// Wind coefficients of the separable modes at time `t`; empty for the other wind kinds.
    fn mode_coefficients(&self, t: f64) -> Vec<T> {
        match (&self.wind_data, self.wind.separable()) {
            (WindData::Separable { n_modes, .. }, Some(modes)) => {
                let mut c = vec![0.0; *n_modes];
                modes.mode_coefficients(t, &mut c);
                c.into_iter().map(T::from_f64).collect()
            }
            _ => Vec::new(),
        }
    }

    /// Evaluates the RHS of element `elem` into `scratch.rhs`.
    #[inline]
    fn element(&self, state: &[T], elem: usize, t: f64, coef: &[T], scratch: &mut Scratch<T>) {
        let n = self.op.n;
        let nn = n * n;
        let base = elem * nn;
        let Scratch {
            work,
            g_a,
            g_b,
            q_out,
            rhs,
        } = scratch;

        for (q, &idx) in q_out.iter_mut().zip(&self.outer_nodes[elem * 4 * n..]) {
            *q = state[idx as usize];
        }

        let phi = &state[base..base + nn];
        let input = match &self.wind_data {
            WindData::Steady(data) => {
                let block = &data[4 * base..4 * (base + nn)];
                ElementInput {
                    phi,
                    g_a: &block[..nn],
                    g_b: &block[nn..2 * nn],
                    inv_j: &block[2 * nn..3 * nn],
                    divergence: Some(&block[3 * nn..]),
                    q_out,
                }
            }
            WindData::Separable { data, n_modes } => {
                let stride = 1 + 2 * n_modes;
                let block = &data[stride * base..stride * (base + nn)];
                g_a.fill(T::ZERO);
                g_b.fill(T::ZERO);
                for (mode, &c) in block[nn..].chunks_exact(2 * nn).zip(coef) {
                    let (m_a, m_b) = mode.split_at(nn);
                    add_scaled(self.simd, c, m_a, g_a);
                    add_scaled(self.simd, c, m_b, g_b);
                }
                ElementInput {
                    phi,
                    g_a,
                    g_b,
                    inv_j: &block[..nn],
                    divergence: None,
                    q_out,
                }
            }
            WindData::General { inv_j } => {
                for k in 0..nn {
                    let (a, b) = mass_flux(&self.mesh, base + k, |lon, lat, xyz, r| {
                        self.wind.velocity_3d(t, lon, lat, xyz, r)
                    });
                    g_a[k] = a;
                    g_b[k] = b;
                }
                ElementInput {
                    phi,
                    g_a,
                    g_b,
                    inv_j: &inv_j[base..base + nn],
                    divergence: None,
                    q_out,
                }
            }
        };

        element_rhs(self.simd, &self.op, &input, work, rhs);
    }

    /// Runs LSRK45 for all `steps`, given as `(t, dt)`, and limits to `bounds` after each one.
    ///
    /// Every stage is one sweep that reads the state from one buffer and writes the new state to
    /// the other, so `u` and `next` trade places from stage to stage.
    fn integrate(
        &self,
        u: &mut Vec<T>,
        du: &mut [T],
        next: &mut Vec<T>,
        steps: &[(f64, f64)],
        bounds: Option<(f64, f64)>,
    ) {
        for len in [u.len(), du.len(), next.len()] {
            assert_eq!(len, self.mesh.total_nodes);
        }
        const STAGES: usize = RK45_A.len();
        let n_sweeps = STAGES * steps.len();
        let modes: Vec<Vec<T>> = steps
            .iter()
            .flat_map(|&(t, dt)| RK45_C.map(|c| self.mode_coefficients(t + c * dt)))
            .collect();

        let nn = self.mesh.n_nodes_elem;
        let n_elems = self.mesh.n_elems;
        let (threads, block) = self.schedule(n_sweeps);
        let states = [SharedNodes::new(u), SharedNodes::new(next)];
        let du = SharedNodes::new(du);

        run_sweeps(
            threads,
            n_sweeps,
            n_elems.div_ceil(block),
            || Scratch::new(self.op.n),
            |scratch, sweep, task| {
                let (step, stage) = (sweep / STAGES, sweep % STAGES);
                let (t, dt) = steps[step];
                let coef = (
                    T::from_f64(RK45_A[stage]),
                    T::from_f64(RK45_B[stage]),
                    T::from_f64(dt),
                );
                // SAFETY: no block of this sweep writes to `states[sweep % 2]`, and `run_sweeps`
                // keeps the sweeps before and after it, which do, from overlapping with this one.
                let state = unsafe { states[sweep % 2].all() };
                for elem in task * block..((task + 1) * block).min(n_elems) {
                    let nodes = elem * nn..(elem + 1) * nn;
                    // SAFETY: as above, and each element belongs to one block of the sweep.
                    let (next, du) = unsafe {
                        (
                            states[(sweep + 1) % 2].range_mut(nodes.clone()),
                            du.range_mut(nodes.clone()),
                        )
                    };
                    self.element(state, elem, t + RK45_C[stage] * dt, &modes[sweep], scratch);
                    stage_update(self.simd, coef, &scratch.rhs, &state[nodes], du, next);
                    if let (Some(bounds), true) = (bounds, stage == STAGES - 1) {
                        limit_element(&self.mesh, elem, next, bounds);
                    }
                }
            },
        );
        if n_sweeps % 2 == 1 {
            std::mem::swap(u, next);
        }
    }

    /// Number of threads for a batch of `n_sweeps` sweeps over the mesh, and elements per block.
    fn schedule(&self, n_sweeps: usize) -> (usize, usize) {
        let work = self.mesh.total_nodes * self.op.n;
        let threads = if work * n_sweeps < MIN_PARALLEL_WORK {
            1
        } else {
            (work / WORK_PER_THREAD).clamp(1, max_threads())
        };
        let blocks = (work / WORK_PER_BLOCK).clamp(threads, MAX_BLOCKS_PER_THREAD * threads);
        (threads, (self.mesh.n_elems / blocks).max(1))
    }
}

/// Nodal buffer that the threads of [`run_sweeps`] read and write in turns.
struct SharedNodes<'a, T> {
    ptr: *mut T,
    len: usize,
    _borrow: PhantomData<&'a mut [T]>,
}

// SAFETY: access goes through `unsafe` methods whose callers rule out data races.
unsafe impl<T: Send + Sync> Sync for SharedNodes<'_, T> {}

impl<'a, T> SharedNodes<'a, T> {
    fn new(nodes: &'a mut [T]) -> Self {
        Self {
            ptr: nodes.as_mut_ptr(),
            len: nodes.len(),
            _borrow: PhantomData,
        }
    }

    /// # Safety
    /// No slice from [`Self::range_mut`] may be alive at the same time.
    unsafe fn all(&self) -> &[T] {
        // SAFETY: `new` borrowed exactly this memory, and the caller rules out aliasing.
        unsafe { slice::from_raw_parts(self.ptr, self.len) }
    }

    /// # Safety
    /// No other slice of this buffer that overlaps `range` may be alive at the same time.
    #[allow(clippy::mut_from_ref)]
    unsafe fn range_mut(&self, range: Range<usize>) -> &mut [T] {
        assert!(range.start <= range.end && range.end <= self.len);
        // SAFETY: the range is in bounds, and the caller rules out aliasing.
        unsafe { slice::from_raw_parts_mut(self.ptr.add(range.start), range.len()) }
    }
}

/// Contravariant mass flux `(J u^a, J u^b)` at node `idx` for a pointwise wind function.
#[inline]
fn mass_flux<T: FloatScalar>(
    mesh: &CubedSphereMesh<T>,
    idx: usize,
    velocity: impl Fn(f64, f64, [f64; 3], f64) -> [f64; 3],
) -> (T, T) {
    let at = |v: &[Vec<T>; 3]| [v[0][idx].to_f64(), v[1][idx].to_f64(), v[2][idx].to_f64()];
    let u = velocity(
        mesh.lon_f64[idx],
        mesh.lat_f64[idx],
        at(&mesh.xyz),
        mesh.config.radius,
    );
    let j = mesh.sqrt_g_f64[idx];
    (
        T::from_f64(j * dot3(u, at(&mesh.contra_alpha))),
        T::from_f64(j * dot3(u, at(&mesh.contra_beta))),
    )
}

fn build_wind_data<T: FloatScalar>(
    mesh: &CubedSphereMesh<T>,
    wind: &dyn WindField,
    op: &Operators<T>,
) -> WindData<T> {
    let nn = mesh.n_nodes_elem;
    let inv_j = |idx: usize| T::from_f64(1.0 / mesh.sqrt_g_f64[idx]);

    if !wind.is_time_dependent() {
        let mut data = vec![T::ZERO; 4 * mesh.total_nodes];
        data.par_chunks_mut(4 * nn)
            .enumerate()
            .for_each(|(elem, block)| {
                let (g_a, rest) = block.split_at_mut(nn);
                let (g_b, rest) = rest.split_at_mut(nn);
                let (inv, div) = rest.split_at_mut(nn);
                for k in 0..nn {
                    let idx = elem * nn + k;
                    (g_a[k], g_b[k]) = mass_flux(mesh, idx, |lon, lat, xyz, r| {
                        wind.velocity_3d(0.0, lon, lat, xyz, r)
                    });
                    inv[k] = inv_j(idx);
                }
                let n = op.n;
                for j in 0..n {
                    for i in 0..n {
                        let mut sum = T::ZERO;
                        for m in 0..n {
                            sum += op.d[i * n + m] * g_a[j * n + m];
                            sum += op.d[j * n + m] * g_b[m * n + i];
                        }
                        div[j * n + i] = op.half_map * inv[j * n + i] * sum;
                    }
                }
            });
        return WindData::Steady(data);
    }

    if let Some(modes) = wind.separable() {
        let n_modes = modes.n_modes();
        let stride = 1 + 2 * n_modes;
        let mut data = vec![T::ZERO; stride * mesh.total_nodes];
        data.par_chunks_mut(stride * nn)
            .enumerate()
            .for_each(|(elem, block)| {
                let (inv, rest) = block.split_at_mut(nn);
                for (k, v) in inv.iter_mut().enumerate() {
                    *v = inv_j(elem * nn + k);
                }
                for (mode, chunk) in rest.chunks_exact_mut(2 * nn).enumerate() {
                    let (m_a, m_b) = chunk.split_at_mut(nn);
                    for k in 0..nn {
                        (m_a[k], m_b[k]) = mass_flux(mesh, elem * nn + k, |lon, lat, xyz, r| {
                            modes.mode_velocity_3d(mode, lon, lat, xyz, r)
                        });
                    }
                }
            });
        return WindData::Separable { data, n_modes };
    }

    WindData::General {
        inv_j: (0..mesh.total_nodes).map(inv_j).collect(),
    }
}

/// Local index of edge node `m`, counted along increasing `alpha` or `beta`.
#[inline]
fn edge_local_idx(side: EdgeSide, n: usize, m: usize) -> usize {
    match side {
        EdgeSide::West => m * n,
        EdgeSide::East => m * n + (n - 1),
        EdgeSide::South => m,
        EdgeSide::North => (n - 1) * n + m,
    }
}

fn build_outer_nodes<T: FloatScalar>(mesh: &CubedSphereMesh<T>) -> Vec<u32> {
    let n = mesh.n_nodes_1d;
    let mut nodes = Vec::with_capacity(4 * n * mesh.n_elems);
    for elem in 0..mesh.n_elems {
        for side in EdgeSide::ALL {
            let nbr = mesh.neighbor(elem, side);
            for m in 0..n {
                let m_nbr = if nbr.is_reversed() { n - 1 - m } else { m };
                let idx = nbr.nbr_elem as usize * mesh.n_nodes_elem
                    + edge_local_idx(nbr.side(), n, m_nbr);
                nodes.push(u32::try_from(idx).expect("mesh has more than u32::MAX nodes"));
            }
        }
    }
    nodes
}

impl<T: FloatScalar> ComputeBackend<T> for CpuBackend<T> {
    type Buffer = Vec<T>;
    type Error = Infallible;

    fn name(&self) -> &'static str {
        "cpu_rayon"
    }

    fn mesh(&self) -> &CubedSphereMesh<T> {
        &self.mesh
    }

    fn allocate_zeros(&self, len: usize) -> Result<Self::Buffer, Self::Error> {
        Ok(vec![T::ZERO; len])
    }

    fn upload(&self, data: &[T]) -> Result<Self::Buffer, Self::Error> {
        Ok(data.to_vec())
    }

    fn download(&self, buf: &Self::Buffer) -> Result<Vec<T>, Self::Error> {
        Ok(buf.clone())
    }

    fn is_finite(&self, buf: &Self::Buffer) -> Result<bool, Self::Error> {
        Ok(buf
            .par_iter()
            .with_min_len(MIN_NODES_PER_TASK)
            .all(|v| v.to_f64().is_finite()))
    }

    fn limit(&self, u: &mut Self::Buffer, bounds: (f64, f64)) -> Result<(), Self::Error> {
        let (threads, block) = self.schedule(1);
        let limit = |(elem, values): (usize, &mut [T])| {
            limit_element(&self.mesh, elem, values, bounds);
        };
        let nn = self.mesh.n_nodes_elem;
        if threads == 1 {
            u.chunks_exact_mut(nn).enumerate().for_each(limit);
        } else {
            u.par_chunks_exact_mut(nn)
                .enumerate()
                .with_min_len(block)
                .for_each(limit);
        }
        Ok(())
    }

    fn compute_advection_rhs(
        &self,
        state: &Self::Buffer,
        rhs: &mut Self::Buffer,
        t: f64,
    ) -> Result<(), Self::Error> {
        assert_eq!(state.len(), self.mesh.total_nodes);
        assert_eq!(rhs.len(), self.mesh.total_nodes);
        let coef = self.mode_coefficients(t);

        rhs.par_chunks_exact_mut(self.mesh.n_nodes_elem)
            .enumerate()
            .with_min_len(self.schedule(1).1)
            .for_each_init(
                || Scratch::new(self.op.n),
                |scratch, (elem, rhs_elem)| {
                    self.element(state, elem, t, &coef, scratch);
                    rhs_elem.copy_from_slice(&scratch.rhs);
                },
            );
        Ok(())
    }

    fn lsrk_stage_update(
        &self,
        u: &mut Self::Buffer,
        du: &mut Self::Buffer,
        rhs: &Self::Buffer,
        rk_a: T,
        rk_b: T,
        dt: T,
    ) -> Result<(), Self::Error> {
        u.par_iter_mut()
            .zip(du.par_iter_mut())
            .zip(rhs.par_iter())
            .with_min_len(MIN_NODES_PER_TASK)
            .for_each(|((u_i, du_i), &r_i)| {
                let new_du = rk_a * *du_i + dt * r_i;
                *du_i = new_du;
                *u_i += rk_b * new_du;
            });
        Ok(())
    }

    fn lsrk45_step(
        &self,
        u: &mut Self::Buffer,
        du: &mut Self::Buffer,
        rhs: &mut Self::Buffer,
        t: f64,
        dt: f64,
    ) -> Result<(), Self::Error> {
        self.integrate(u, du, rhs, &[(t, dt)], None);
        Ok(())
    }

    fn lsrk45_steps(
        &self,
        u: &mut Self::Buffer,
        du: &mut Self::Buffer,
        rhs: &mut Self::Buffer,
        steps: &[(f64, f64)],
        bounds: Option<(f64, f64)>,
    ) -> Result<(), Self::Error> {
        self.integrate(u, du, rhs, steps, bounds);
        Ok(())
    }
}
