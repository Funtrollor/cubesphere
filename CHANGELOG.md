# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/). Until 1.0, minor versions may contain breaking API changes.

## [Unreleased]

### Added
- `NumericalFlux` (upwind / central / blended α) shared by the CPU and CUDA backends; every α conserves mass to machine precision.
- Discrete energy diagnostic `E = ∫ φ² dS` (`compute_energy`) and `energy_initial` / `energy_final` / `energy_rel_change` in `ErrorMetrics`.
- `--flux` CLI option and an `energy_history` array in the JSON report.
- `EquidistantProjection::analytical_jacobian`.
- Verification tests for the semi-discrete energy structure, energy evolution per flux, and equidistant geometry.
- Plotting scripts in `scripts/` (`plot_convergence.py`, `plot_grids.py`, `pvd_to_gif.py`) and README figures in `docs/images/`.
- `scripts/check_vtu.py` reads `.vtu` output with the official VTK library; CI runs it for f64 and f32, and checks that every crate packages for crates.io.
- MIT `LICENSE` file, CI workflow (fmt, clippy, tests on Linux/Windows/macOS, docs, MSRV, scripts), `CONTRIBUTING.md`, `CITATION.cff`.
- Weekly scheduled CI run on the latest stable Rust, and Dependabot updates for GitHub Actions and the CPU workspace's Cargo dependencies.
- API documentation for every public item, with `#![warn(missing_docs)]` and a runnable crate-level example per library crate.
- `cubesphere` facade crate that re-exports the workspace libraries, with a `prelude`.
- `run_lsrk45_observed`, which streams output frames to a closure instead of storing them, and `PvdSeries` for writing ParaView series frame by frame.
- `SimulationError`: invalid settings and non-finite solutions are reported as errors. `ComputeBackend::is_finite` backs the check.
- `ComputeBackend::lsrk45_steps`, which takes a batch of time steps in one call. The drivers use it, and the default implementation calls `lsrk45_step` in a loop.
- `SeparableWind` for time-dependent winds that are sums of steady modes; implemented by `NairLauritzenFlow`.
- `CubedSphereMesh::interpolate_to` and `basis::lagrange_basis` for spectrally accurate interpolation between meshes.
- `cubesphere converge --reference K,p` measures errors against a finer run when no exact solution exists.
- `Limiter` (`SimulationConfig::limiter`, `--limiter`): conservative, optimization-based positivity and initial-range limiting after Guba, Taylor & St-Cyr (2014). It runs natively on the CPU and GPU backends; `ComputeBackend::limit` defaults to a round trip through host memory for others.
- The standard transport test suite of Lauritzen et al. (2012): `cubesphere suite`, the fields `GaussianHills`, `CosineBells`, `CorrelatedCosineBells` and `SlottedCylinders`, the wind `DivergentFlow`, and the diagnostics `filament_preservation` and `compute_mixing`.
- `MeshConfig::validate`, `FloatScalar::mul_add`, and the CLI flag `--version`.
- crates.io metadata (`repository`, `readme`, `keywords`, `categories`, `rust-version = "1.87"`).

### Changed
- **Breaking:** crates renamed from `cs-*` to `cubesphere-*` (`cubesphere-core`, `cubesphere-equations`, `cubesphere-solver`, `cubesphere-backend-cpu`, `cubesphere-io`, `cubesphere-cli`, `cubesphere-backend-cuda`). The CLI binary is now `cubesphere`.
- The CPU backend is 5 to 11 times faster on meshes of 10,000 to 400,000 nodes (f64, 24 threads on Windows; far more in virtual machines such as WSL2, where many threads used to be slower than one): order-specialized AVX2 + FMA kernels chosen at run time, one fused sweep per Runge-Kutta stage, precomputed wind modes, and threads that stay awake for a whole batch of time steps, each on its own share of the mesh. Results change only at round-off level and may differ between CPUs at that level.
- The default CFL number is 1.25 instead of 0.5 (`DEFAULT_CFL`), so runs take 60% fewer steps. Set 0.5 to reproduce earlier output.
- **Breaking:** `SimulationConfig` has the new field `limiter`; `WindKind` and `InitialKind` have new variants.
- **Breaking:** the `run_lsrk45_*` functions return `SimulationError<B::Error>` and no longer panic on invalid settings.
- **Breaking:** `ComputeBackend::lsrk45_step` leaves the contents of `du` and `rhs` unspecified.
- `SimulationConfig::save_frames = N` now yields `N + 1` evenly spaced frames instead of an approximate count.
- `.vtu` files use raw binary data in the field's own precision instead of 13-digit ASCII; `scripts/pvd_to_gif.py` reads the new format only.
- The CLI reports bad input and I/O failures as messages with exit code 1 instead of panicking, and rejects options that were silently ignored (`converge --precision f32`, `--pvd-dir` without `--frames`).
- The `solid_body` example moved to the `cubesphere` crate.
- Repository renamed to `Funtrollor/cubesphere`.
- The original prototype files (`P2_new.ipynb`, `NPDE.pdf`, `spherical_advection_clean.gif`) moved to `archive/prototype/`.
- `Cargo.lock` is now committed for reproducible builds of the CLI and the CUDA backend.
- The README is now in English; the Traditional Chinese version is `README.zh-TW.md`.

### Fixed
- A zero, negative or NaN CFL number made the driver loop forever or panic.
- Runs much shorter than one time unit could stop before the final time, because the end-time tolerance was absolute.
- The CI job for the minimum supported Rust version is no longer a target for Dependabot bumps.
- Both lock files used `serde` 1.0.229, which was yanked from crates.io; they now use 1.0.230.
- Stale L∞ values (p ≥ 12) in the README p-refinement table.

## [0.2.0] - 2026-11-13

### Added
- First modular Rust workspace, refactored from the `P2_new.ipynb` prototype: LGL spectral elements on a K×K-per-face cubed sphere, equiangular and equidistant projections, split-form divergence with conservative SBP-SAT coupling, and Carpenter–Kennedy LSRK45 with Neumaier-compensated time accumulation.
- Solid-body rotation and Nair & Lauritzen (2010) Case 4 deformational flow, plus Gaussian, cosine-bell, twin-Gaussian and constant initial fields.
- Rayon CPU backend, generic `f64`/`f32` precision, VTK/CSV/JSON output, and the `info` / `run` / `converge` / `bench` CLI.
- Experimental `cuda-oxide` GPU backend with a GPU–CPU parity checker.

[Unreleased]: https://github.com/Funtrollor/cubesphere/compare/f99de7f...HEAD
[0.2.0]: https://github.com/Funtrollor/cubesphere/commit/f99de7f
