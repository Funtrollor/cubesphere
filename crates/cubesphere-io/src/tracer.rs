//! Diagnostics of the standard transport test suite that need no exact solution:
//! Lauritzen et al. (2012), Geosci. Model Dev. 5, 887-901,
//! <https://doi.org/10.5194/gmd-5-887-2012>.

use cubesphere_core::{CubedSphereMesh, FloatScalar};
use serde::{Deserialize, Serialize};

/// Quadrature weight (spherical area) of every node.
fn node_areas<T: FloatScalar>(mesh: &CubedSphereMesh<T>) -> impl Iterator<Item = f64> + '_ {
    let n = mesh.n_nodes_1d;
    let w = &mesh.weights_1d_f64;
    mesh.sqrt_g_f64
        .iter()
        .enumerate()
        .map(move |(k, g)| w[k / n % n] * w[k % n] * g)
}

/// Area where `field >= threshold`, as a percentage of the same area for `initial` (Eq. 30).
///
/// A non-divergent wind keeps it at 100. Diffusion lowers it for high thresholds and raises it for
/// low ones. Returns 0 if `initial` never reaches the threshold.
///
/// # Panics
/// Panics if a field length differs from `mesh.total_nodes`.
pub fn filament_preservation<T: FloatScalar>(
    mesh: &CubedSphereMesh<T>,
    initial: &[T],
    field: &[T],
    threshold: f64,
) -> f64 {
    let area = |values: &[T]| -> f64 {
        assert_eq!(values.len(), mesh.total_nodes);
        let areas = node_areas(mesh).zip(values);
        // Nodes that sit exactly on the threshold must not drop out through round-off.
        let threshold = threshold - 1e-12 * threshold.abs();
        areas
            .filter(|(_, v)| v.to_f64() >= threshold)
            .fold(0.0, |sum, (a, _)| sum + a)
    };
    match area(initial) {
        0.0 => 0.0,
        before => 100.0 * area(field) / before,
    }
}

/// Numerical mixing of two nonlinearly related tracers, split by its character (Eqs. C1-C5).
///
/// Each entry is the area-weighted mean normalized distance of the `(chi, xi)` pairs in its class
/// from the initial relation `xi = 0.9 - 0.8 chi^2` on `0.1 <= chi <= 1`. The classes are disjoint.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MixingDiagnostics {
    /// `l_r`: pairs on the concave side of the relation, as physical mixing would produce.
    pub real: f64,
    /// `l_u`: spurious unmixing that stays within the initial range of both tracers.
    pub range_preserving: f64,
    /// `l_o`: spurious unmixing outside the initial range.
    pub overshooting: f64,
}

const CHI: (f64, f64) = (0.1, 1.0);
const XI: (f64, f64) = (0.1, 0.892);

fn relation(chi: f64) -> f64 {
    0.9 - 0.8 * chi * chi
}

/// Shortest distance from `(chi, xi)` to the relation, each axis scaled by its range (Eq. B1).
fn distance_to_relation(chi: f64, xi: f64) -> f64 {
    let distance = |x: f64| {
        let x = x.clamp(CHI.0, CHI.1);
        ((chi - x) / (CHI.1 - CHI.0)).hypot((xi - relation(x)) / (XI.1 - XI.0))
    };
    // Stationary points solve x^3 + p x = q. The endpoints cover the clamped minimum.
    let p = 1.25 * xi - 0.52;
    let q = 0.605 * chi;
    let discriminant = 0.25 * q * q + p * p * p / 27.0;
    let interior = if discriminant >= 0.0 {
        let root = discriminant.sqrt();
        distance((0.5 * q + root).cbrt() + (0.5 * q - root).cbrt())
    } else {
        let amplitude = 2.0 * (-p / 3.0).sqrt();
        let angle = (4.0 * q / amplitude.powi(3)).clamp(-1.0, 1.0).acos() / 3.0;
        (0..3)
            .map(|k| distance(amplitude * (angle - std::f64::consts::TAU / 3.0 * k as f64).cos()))
            .fold(f64::INFINITY, f64::min)
    };
    interior.min(distance(CHI.0)).min(distance(CHI.1))
}

/// Mixing diagnostics for `chi` and `xi`, transported by the same wind from the initial fields
/// `CosineBells` and `CorrelatedCosineBells` of `cubesphere-equations`. Usually evaluated at half
/// the flow period, when the filaments are thinnest.
///
/// # Panics
/// Panics if a field length differs from `mesh.total_nodes`.
pub fn compute_mixing<T: FloatScalar>(
    mesh: &CubedSphereMesh<T>,
    chi: &[T],
    xi: &[T],
) -> MixingDiagnostics {
    assert_eq!(chi.len(), mesh.total_nodes);
    assert_eq!(xi.len(), mesh.total_nodes);
    let (mut real, mut range_preserving, mut overshooting, mut total) = (0.0, 0.0, 0.0, 0.0);
    for ((area, chi), xi) in node_areas(mesh).zip(chi).zip(xi) {
        let (chi, xi) = (chi.to_f64(), xi.to_f64());
        let chord = XI.1 - (XI.1 - XI.0) / (CHI.1 - CHI.0) * (chi - CHI.0);
        let chi_in_range = (CHI.0..=CHI.1).contains(&chi);
        let class = if chi_in_range && (chord..=relation(chi)).contains(&xi) {
            &mut real
        } else if chi_in_range && (XI.0..=XI.1).contains(&xi) {
            &mut range_preserving
        } else {
            &mut overshooting
        };
        *class += area * distance_to_relation(chi, xi);
        total += area;
    }
    MixingDiagnostics {
        real: real / total,
        range_preserving: range_preserving / total,
        overshooting: overshooting / total,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubesphere_core::MeshConfig;

    #[test]
    fn test_distance_matches_brute_force() {
        for i in 0..=28 {
            for j in 0..=28 {
                let (chi, xi) = (-0.2 + 0.05 * i as f64, -0.2 + 0.05 * j as f64);
                let brute = (0..=20_000)
                    .map(|k| {
                        let x = 0.1 + 0.9 * k as f64 / 20_000.0;
                        ((chi - x) / 0.9).hypot((xi - relation(x)) / 0.792)
                    })
                    .fold(f64::INFINITY, f64::min);
                let d = distance_to_relation(chi, xi);
                assert!(d <= brute + 1e-14 && brute - d < 1e-4, "chi={chi} xi={xi}");
            }
        }
    }

    #[test]
    fn test_mixing_classes() {
        let mesh = CubedSphereMesh::<f64>::from_config(MeshConfig::default());
        let mix = |chi: f64, xi: f64| {
            let (chi, xi) = (vec![chi; mesh.total_nodes], vec![xi; mesh.total_nodes]);
            let m = compute_mixing(&mesh, &chi, &xi);
            [m.real, m.range_preserving, m.overshooting].map(|v| v > 1e-12)
        };
        assert_eq!(mix(0.5, relation(0.5)), [false, false, false]);
        assert_eq!(mix(0.5, relation(0.5) - 0.05), [true, false, false]);
        assert_eq!(mix(0.5, relation(0.5) + 0.05), [false, true, false]);
        assert_eq!(mix(0.5, 0.3), [false, true, false]); // below the chord
        assert_eq!(mix(0.05, 0.5), [false, false, true]);
        assert_eq!(mix(0.5, 0.95), [false, false, true]);
    }

    #[test]
    fn test_filament_preservation() {
        let mesh = CubedSphereMesh::<f64>::from_config(MeshConfig {
            num_elem_per_face: 4,
            ..MeshConfig::default()
        });
        let z = &mesh.xyz[2];
        let halved: Vec<f64> = z.iter().map(|v| 0.5 * v).collect();
        assert_eq!(filament_preservation(&mesh, z, z, 0.3), 100.0);
        assert_eq!(filament_preservation(&mesh, z, &halved, 0.6), 0.0);
        assert_eq!(filament_preservation(&mesh, &halved, z, 0.6), 0.0);
        let half_threshold = filament_preservation(&mesh, z, &halved, 0.2);
        assert!(half_threshold > 50.0 && half_threshold < 100.0);
    }
}
