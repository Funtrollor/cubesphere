# cubesphere

[![CI](https://github.com/Funtrollor/cubesphere/actions/workflows/ci.yml/badge.svg)](https://github.com/Funtrollor/cubesphere/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![MSRV 1.87](https://img.shields.io/badge/rustc-1.87%2B-orange.svg)

**English** | [繁體中文](README.zh-TW.md)

A high-order **cubed-sphere spectral element** solver for transport on the sphere, written in pure Rust,
with an experimental GPU backend built on NVIDIA's pure-Rust CUDA toolchain
([`cuda-oxide`](https://github.com/NVIDIA/cuda-rust)).

It solves the scalar advection equation `∂φ/∂t + ∇·(φu) = 0` on a sphere of radius `R` with:

- **Legendre–Gauss–Lobatto spectral elements** on a `6 × K × K` cubed-sphere grid, with the
  **equiangular** or **equidistant** gnomonic projection;
- a **split-form volume divergence** with **SBP-SAT** interface coupling. The discrete mass is
  conserved to machine precision (~1e-15) for every mesh, projection and wind field;
- a selectable **α-flux family** (upwind, central or blended) with a **discrete energy diagnostic**;
- an optional **mass-conserving limiter** that keeps tracers non-negative or within their initial range;
- **Carpenter–Kennedy low-storage RK45** time stepping with Neumaier-compensated time accumulation,
  which reaches the f64 round-off floor (L2 ≈ 3e-14);
- generic **`f64` / `f32`** precision and a multi-core CPU backend (Rayon, with AVX2 + FMA selected at run
  time) that sustains up to 2.5 billion f64 node updates per second on a 12-core desktop;
- binary **VTK** (ParaView), **CSV** and **JSON** output, written while the run progresses.

Verified: exponential p-convergence, `O(h^{p+1})` h-convergence, 4th-order temporal convergence,
cross-pole advection without polar singularities, and the standard transport test suite of
[Lauritzen et al. (2012)](https://doi.org/10.5194/gmd-5-887-2012), including its divergent wind.

![Nair & Lauritzen Case 4 deformational flow, K = 8, p = 5](docs/images/deformational.gif)

---

## Contents

- [Quick start](#quick-start)
- [Using it as a library](#using-it-as-a-library)
- [Workspace layout](#workspace-layout)
- [Numerical method](#numerical-method)
- [Verification and benchmarks](#verification-and-benchmarks)
- [Visualization](#visualization)
- [GPU backend](#gpu-backend-experimental)
- [Contributing, citing, license](#contributing-citing-license)

---

## Quick start

You need stable Rust **1.87 or newer**. No GPU or CUDA toolkit is needed for the CPU workspace.

```bash
git clone https://github.com/Funtrollor/cubesphere.git
cd cubesphere
cargo test --workspace --release           # unit + verification tests
cargo build --release -p cubesphere-cli    # builds target/release/cubesphere
```

Common commands:

```bash
# Mesh info and surface-area quadrature accuracy
./target/release/cubesphere info --k 8 --order 4 --projection equiangular

# One revolution of solid-body rotation tilted 45° (crosses cube corners), with VTK + JSON output
./target/release/cubesphere run --k 8 --order 4 --wind solid-body --initial gaussian \
  --alpha0-deg 45 --periods 1.0 \
  --vtk-out out/solid_final.vtu --json-out out/solid_metrics.json

# Nair & Lauritzen Case 4 deformational flow, writing a ParaView time series
./target/release/cubesphere run --k 8 --order 5 --wind deformational --initial twin-gaussian \
  --periods 1.0 --frames 20 --pvd-dir out/deform_anim

# Convergence studies: h-, p- or dt-refinement, with an optional CSV report
./target/release/cubesphere converge --mode h --ks 2,4,8,16,24 --order 3 --cfl 0.5 \
  --alpha0-deg 45 --wind solid-body --initial gaussian --csv-out out/h_conv.csv
./target/release/cubesphere converge --mode p --k 1 --orders 8,10,12,14,16,18,20,22 --cfl 0.5 \
  --alpha0 0 --wind solid-body --initial gaussian --csv-out out/p_conv.csv
./target/release/cubesphere converge --mode t --k 1 --order 28 --alpha0 0 \
  --wind solid-body --initial gaussian --dts 3.2e-4,1.6e-4,8.0e-5,4.0e-5

# Error at maximum deformation (T/2), where no exact solution exists: compare with a finer run
./target/release/cubesphere converge --mode h --ks 4,8,16 --order 4 --wind deformational \
  --periods 0.5 --reference 24,7

# Keep a discontinuous tracer within its initial range
./target/release/cubesphere run --k 15 --order 4 --wind deformational --initial slotted-cylinders \
  --limiter initial-bounds

# Standard transport test suite (Lauritzen et al. 2012) at 3, 1.5 and 0.75 degrees
./target/release/cubesphere suite --ks 5,10,20 --order 6

# Numerical flux: upwind (default) | central | a blending weight alpha in [0, 1]
# --frames also prints the energy history and stores it as energy_history in the JSON report
./target/release/cubesphere run --k 4 --order 3 --wind solid-body --initial gaussian \
  --alpha0-deg 45 --flux central --frames 10 --json-out out/central_metrics.json

# Multi-threaded throughput benchmark
./target/release/cubesphere bench --k 16 --order 4 --steps 200 --precision f64
```

Run `./target/release/cubesphere --help` for every option.

---

## Using it as a library

The `cubesphere` crate re-exports the whole workspace; `cubesphere::prelude` has the common types.
It is not on crates.io yet, so depend on the repository:

```toml
[dependencies]
cubesphere = { git = "https://github.com/Funtrollor/cubesphere" }
```

The workspace ships this runnable example (`cargo run --release -p cubesphere --example solid_body`):

```rust
use std::f64::consts::FRAC_PI_4;
use std::sync::Arc;

use cubesphere::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 6 * 8 * 8 elements of polynomial order 4 on the unit sphere.
    let mesh = Arc::new(CubedSphereMesh::<f64>::from_config(MeshConfig {
        radius: 1.0,
        num_elem_per_face: 8,
        poly_order: 4,
        projection: ProjectionKind::Equiangular,
    }));
    let equation = ScalarAdvection::solid_body(
        SolidBodyRotation::new(FRAC_PI_4, None),
        Arc::new(GaussianBell::default()),
    );
    let backend =
        CpuBackend::from_equation(Arc::clone(&mesh), &equation).with_flux(NumericalFlux::Upwind);

    // One revolution with the default CFL number.
    let out = run_lsrk45_simulation(&backend, &equation, &SimulationConfig::default())?;
    let exact = equation.evaluate_exact(&mesh, out.t_final);
    let m = compute_diagnostics(&mesh, &out.initial, &out.final_state, exact.as_deref());
    println!("L2 = {:.2e}, mass error = {:.1e}", m.l2_rel, m.mass_rel_err); // 3.18e-5, ~3e-15
    Ok(())
}
```

- **Custom physics:** implement `WindField` or `ScalarField`. A time-dependent wind that is a sum of
  steady patterns can also implement `SeparableWind`, which spares the CPU backend from evaluating it at
  every node and stage.
- **Long time series:** `run_lsrk45_observed` passes each frame to a closure instead of storing them all;
  `PvdSeries` writes them for ParaView.
- **Errors:** invalid settings and solutions that blow up to NaN or infinity return a `SimulationError`.
- **Comparing resolutions:** `CubedSphereMesh::interpolate_to` evaluates a field on another mesh with
  spectral accuracy.

API documentation: `cargo doc --workspace --no-deps --open`.

> The crates are pre-1.0. The API may change between minor versions; see [CHANGELOG.md](CHANGELOG.md).

---

## Workspace layout

```
cubesphere/
├── crates/
│   ├── cubesphere/               # facade: re-exports the libraries below, prelude, examples/
│   ├── cubesphere-core/          # FloatScalar (f64/f32), LGL basis, projections, 6·K·K mesh topology
│   ├── cubesphere-equations/     # ScalarAdvection, wind fields, initial fields
│   ├── cubesphere-solver/        # ComputeBackend<T> trait, NumericalFlux, CFL, LSRK45
│   ├── cubesphere-backend-cpu/   # Rayon + SIMD backend, verification tests
│   ├── cubesphere-io/            # error norms, mass/energy diagnostics, VTK/CSV/JSON
│   ├── cubesphere-cli/           # the `cubesphere` command-line tool
│   └── cubesphere-backend-cuda/  # experimental GPU backend (separate workspace)
├── scripts/                      # Python plotting scripts
├── docs/                         # CUDA setup guides and README figures
└── archive/prototype/            # the original Jupyter prototype and course report
```

The dependency graph is strictly layered:

```
cubesphere, cubesphere-cli ─► cubesphere-backend-cpu / cubesphere-io ─► cubesphere-solver ─► cubesphere-equations ─► cubesphere-core
                                                                               ▲
cubesphere-backend-cuda (standalone workspace) ────────────────────────────────┘  implements ComputeBackend<T>
```

The CUDA crate is excluded from the root workspace, so `cargo test` never needs a GPU, the CUDA toolkit
or a nightly toolchain.

---

## Numerical method

**Grid.** Each of the six cube faces is split into `K × K` elements with local angular coordinates
`(α, β) ∈ [-π/4, π/4]²`. Both projections have analytical Jacobians, and unit tests check them
against the numerical metric:
equiangular `√g = R² / (ρ³ cos²α cos²β)` with `x = tan α`, `y = tan β`, and
equidistant `√g = (4/π)² R² / ρ³` with `x = 4α/π`, `y = 4β/π`, where `ρ = √(1 + x² + y²)`.

![Equiangular and equidistant grids, K = 4 element edges (bold) and p = 4 LGL lines (thin)](docs/images/grids.png)

The faces are connected in a staircase layout:

![Staircase panel layout and connectivity](docs/images/staircase_connectivity.png)

**Wind.** Solid-body rotation is evaluated as `u = ω × r` in 3-D Cartesian space and projected onto
the contravariant basis `(e^α, e^β)`, so there is no `cos θ → 0` singularity at the poles.

**Space.** The volume term uses the split form of the divergence. Elements are coupled weakly through
SAT penalties of the α-flux family,
`SAT = -½ (v_n − α|v_n|)(q_out − q_in) / w`.
`α = 1` is upwind and dissipates energy at interfaces; `α = 0` is central and its interface coupling
is exactly energy neutral (the tests check that `ML + LᵀM` is diagonal). Every α conserves mass.

**Time.** Carpenter–Kennedy 5-stage, 4th-order low-storage RK. The time step is
`Δt = CFL · π / (2 K p² ν_max)`, where `ν_max = max(|u^α| + |u^β|)`, which is independent of the radius `R`.
The default CFL number is 1.25. Orders `p ≥ 2` were stable up to at least 2.5 in every wind, projection and flux we
tried; the worst case (`p = 1`, central flux) up to 1.5. The time error grows like `CFL⁴`, so use a
smaller value only when aiming at round-off accuracy.

**Limiter.** `--limiter positivity` or `initial-bounds` (`SimulationConfig::limiter`) acts after every
step on the elements that leave the bounds. It takes the closest nodal values, in the element's
mass-weighted L2 norm, that respect the bounds and keep the element's mass, following the
optimization-based limiters of [Guba, Taylor & St-Cyr (2014)](https://doi.org/10.1016/j.jcp.2014.02.029).
An element whose mean is already out of bounds becomes constant, so violations are not strictly
impossible; in the test suite they stay below 1e-8. `initial-bounds` clips well-resolved smooth peaks
slightly, because the nodes miss the true maximum; use `positivity` there.

---

## Verification and benchmarks

All numbers below come from `cargo build --release`. Errors are reproducible to round-off on any machine.
The refinement and energy tables use CFL 0.5. Reproduce the tables with the `converge` commands above and plot them with
[`scripts/plot_convergence.py`](scripts/plot_convergence.py).

### p-refinement (`K = 1`, `α0 = 0`, gaussian, equiangular, CFL 0.5)

| p | DOFs | L2 rel. error | L∞ error | mass rel. error |
| --- | --- | --- | --- | --- |
| 8 | 486 | 9.50e-3 | 1.39e-2 | 1.2e-15 |
| 12 | 1014 | 7.39e-5 | 2.20e-4 | 1.5e-15 |
| 16 | 1734 | 4.19e-7 | 2.35e-6 | 9.9e-16 |
| 20 | 2646 | 2.00e-9 | 1.30e-8 | 5.0e-16 |
| 22 | 3174 | 1.27e-10 | 9.00e-10 | 1.3e-15 |

![p-refinement](docs/images/p_convergence.png)

### h-refinement (`p = 3`, `α0 = π/4` across cube corners; theory `O(h⁴)`)

| K | DOFs | L2 rel. error | order | L∞ error | order | mass rel. error |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 384 | 1.14e-1 | – | 1.35e-1 | – | 8.2e-16 |
| 4 | 1536 | 1.00e-2 | 3.51 | 1.39e-2 | 3.28 | 2.1e-15 |
| 8 | 6144 | 5.32e-4 | **4.24** | 1.47e-3 | 3.25 | 2.0e-15 |
| 16 | 24576 | 3.33e-5 | **4.00** | 1.47e-4 | 3.31 | 1.8e-15 |
| 24 | 55296 | 6.75e-6 | **3.93** | 3.25e-5 | 3.73 | 8.3e-16 |

With `p = 4` the observed L2 order is 4.84 at `K = 16` (theory `O(h⁵)`).

![h-refinement](docs/images/h_convergence_p3.png)

### Time-step refinement (`K = 1`, `p = 28`, LSRK45; theory `O(Δt⁴)`)

| Δt | steps | L2 rel. error | order |
| --- | --- | --- | --- |
| 3.2e-4 | 3125 | 4.33e-10 | – |
| 1.6e-4 | 6250 | 2.71e-11 | **4.00** |
| 8.0e-5 | 12500 | 1.69e-12 | **4.00** |
| 4.0e-5 | 25000 | 1.13e-13 | **3.90** |

![dt-refinement](docs/images/t_convergence.png)

### Other verification

- **Machine-precision floor:** a single-element Gaussian (`K = 1`, `p = 32`, CFL 0.125) reaches
  L2 = 3.4e-14; a constant field is preserved exactly (all errors `0`).
- **Cross-pole advection** (`K = 2`, `α0 = π/2`): exponential p-convergence down to 1.0e-7 at `p = 12`.
- **Nair & Lauritzen Case 4** (`p = 5`, twin Gaussian, `T = 5`): L2 = 1.78e-1 → 2.14e-2 → 2.42e-3 for
  `K = 4, 8, 12`, with mass errors below 4e-15.

### Standard transport test suite

`cubesphere suite` runs the experiments of
[Lauritzen et al. (2012)](https://doi.org/10.5194/gmd-5-887-2012): order of convergence, "minimal"
resolution, filament preservation, slotted cylinders, mixing of correlated tracers and a divergent wind.
Results at 1.5° mean node spacing (default CFL, upwind), next to the values that paper prints for the
third-order finite-volume scheme CSLAM:

| experiment | p = 3, K = 20 | p = 6, K = 10 | CSLAM |
| --- | --- | --- | --- |
| Gaussian hills, L2 | 1.4e-2 | 1.3e-3 | figure only |
| slotted cylinders, L2 / L∞ | 0.30 / 0.83 | 0.24 / 0.75 | 0.24 / 0.79 |
| slotted cylinders with limiter, L2 / L∞ | 0.31 / 0.83 | 0.28 / 0.78 | 0.26 / 0.80 |
| divergent wind, cosine bells, L2 / L∞ | 1.4e-2 / 2.5e-2 | 5.8e-3 / 1.4e-2 | 1.90e-2 / 3.22e-2 |

With `p = 6` the cosine bells reach the suite's error threshold of 0.033 at a spacing of 1.79° (1.53° with
`initial-bounds`). The limiter reduces the overshooting part of the tracer mixing from 9e-4 to below 1e-12.

### Numerical flux and energy (`K = 4`, `p = 3`, `α0 = π/4`, one revolution)

| initial field | flux | energy change `E(T)/E(0) − 1` | L2 rel. error |
| --- | --- | --- | --- |
| gaussian | upwind | −1.59e-3 (monotone decay) | 1.00e-2 |
| gaussian | α = 0.5 | −1.01e-3 | 9.23e-3 |
| gaussian | central | +1.06e-5 (oscillates) | 1.54e-2 |
| cosine bell | upwind | −2.51e-1 | 3.61e-1 |
| cosine bell | central | −3.52e-5 | 6.29e-1 |

Upwind trades energy dissipation for smaller errors. Central barely dissipates but has larger dispersion
error, which is most visible on the only-C¹ cosine bell.

### CPU throughput (`cubesphere bench --steps 1000`, AMD Ryzen 9 9900X, 12 cores / 24 threads)

Throughput in million node updates per second (MDOF-stages/s); one LSRK45 step has five stages.

| mesh | DOFs | solid body, f64 | solid body, f32 | deformational, f64 | f64, one thread |
| --- | --- | --- | --- | --- | --- |
| K = 4, p = 4 | 2,400 | 630 | 552 | 359 | 195 |
| K = 8, p = 4 | 9,600 | 1058 | 1047 | 740 | 194 |
| K = 16, p = 4 | 38,400 | 1386 | 1414 | 991 | 194 |
| K = 16, p = 8 | 124,416 | 2225 | 2398 | 1655 | 278 |
| K = 32, p = 7 | 393,216 | 2532 | 2783 | 1321 | 323 |

Measured on Windows 11; values are medians of five runs, and single runs vary by about 10%. WSL2 on the
same machine reaches similar numbers. The threads stay awake for a batch of up to 100 time steps, so
custom drivers should prefer `lsrk45_steps` over repeated `lsrk45_step` calls, especially in virtual
machines, where waking threads is expensive.

---

## Visualization

- `run --pvd-dir <dir> --frames <N>` writes a ParaView time series (`frame.pvd` plus `.vtu` files) of the
  initial state and `N` evenly spaced frames. Files are raw binary VTU, and the series is readable while
  the run is still going.
  Each `(p+1)²` element is split into `p²` `VTK_QUAD` cells.
- `run --vtk-out <file.vtu>` writes the point fields `phi`, `initial`, `exact` (when available), `error`
  and `sqrt_g`.

Three Python scripts in [`scripts/`](scripts/) make figures without ParaView. They need only
`numpy`, `matplotlib` and `pillow`:

| script | input | output |
| --- | --- | --- |
| [`plot_convergence.py`](scripts/plot_convergence.py) | CSV files from `cubesphere converge --csv-out` | convergence curves; detects h/p/t mode and adds `O(h^{p+1})` or `O(Δt⁴)` reference lines |
| [`plot_grids.py`](scripts/plot_grids.py) | `--k`, `--order` | 3-D grids for both projections, using the solver's face mapping |
| [`pvd_to_gif.py`](scripts/pvd_to_gif.py) | `frame.pvd` from `cubesphere run --pvd-dir` | longitude–latitude animated GIF with a fixed colour scale |
| [`check_vtu.py`](scripts/check_vtu.py) | `.vtu` files | checks the files with the official VTK library (needs `pip install vtk`) |

```bash
pip install numpy matplotlib pillow
python scripts/plot_convergence.py out/p_conv.csv -o docs/images/p_convergence.png
python scripts/plot_grids.py --k 4 --order 4 -o docs/images/grids.png
python scripts/pvd_to_gif.py out/deform_anim/frame.pvd -o docs/images/deformational.gif --fps 6
```

---

## GPU backend (experimental)

[`crates/cubesphere-backend-cuda`](crates/cubesphere-backend-cuda/) implements the same
`ComputeBackend<T>` trait (f64 and f32) with NVIDIA's [`cuda-rust`](https://github.com/NVIDIA/cuda-rust)
(`cuda-oxide`). The volume term and all four SAT edges run in one fused kernel with one thread per
degree of freedom, and the whole LSRK45 loop stays in device memory.

On an RTX 5070 Ti (sm_120, CUDA 12.9, `cargo-oxide 0.4.0`), the `gpu_parity` checker matches the CPU
backend to about 1e-14 in f64 for the upwind, central and blended fluxes and for the limiter (1e-13 after
7,000 limited steps at `K = 32`), and to about 3e-6 in f32. At `K = 32, p = 4` it ran about 2 times (f64) and
5 times (f32) as fast as the CPU backend on a Ryzen 9 9900X.

It is a **separate workspace** that needs an NVIDIA GPU, the CUDA toolkit, `libclang` and a pinned
toolchain, and it depends on git-only crates, so it is not published to crates.io. Setup guides:
[native Windows 11](docs/WINDOWS_CUDA_OXIDE.md) · [WSL2 Ubuntu 24.04](docs/WSL2_CUDA_OXIDE.md).

```powershell
cd crates\cubesphere-backend-cuda
cargo oxide doctor
cargo oxide run --bin gpu_parity
```

---

## Contributing, citing, license

- Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md); every numerical change needs a
  verification test.
- If you use cubesphere in research, please cite it using [`CITATION.cff`](CITATION.cff)
  (GitHub's "Cite this repository" button generates BibTeX).
- The project started as a university course project. The original Jupyter prototype and report are
  kept in [`archive/prototype/`](archive/prototype/), and the interactive demo is at
  <https://funtrollor.github.io/cubesphere/>.
- Released under the [MIT License](LICENSE).
