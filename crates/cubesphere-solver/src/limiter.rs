//! Conservative bound-preserving limiter for tracers with sharp gradients.
use std::fmt::{self, Display, Formatter};
use std::str::FromStr;

use cubesphere_core::{CubedSphereMesh, FloatScalar};
use serde::{Deserialize, Serialize};

/// Limiter applied to the solution after every time step.
///
/// High-order polynomials over- and undershoot near sharp gradients. The limiter replaces each
/// offending element by the closest nodal values, in the element's mass-weighted L2 norm, that lie
/// within the bounds and have the same mass (Guba, Taylor & St-Cyr, 2014). The global mass is
/// therefore unchanged, and elements within the bounds are not touched.
///
/// An element whose *mean* is out of bounds is set to that mean, because no conservative local
/// fix exists. The scheme does not rule this out, so the bounds hold up to such cases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Limiter {
    /// No limiting.
    #[default]
    None,
    /// Keep the solution non-negative.
    Positivity,
    /// Keep the solution within the minimum and maximum of the initial nodal values. Suited to
    /// non-divergent winds, whose exact solutions never leave that range. The nodes usually miss the
    /// true peak of a smooth field, so well-resolved peaks are clipped slightly; prefer
    /// [`Self::Positivity`] there.
    InitialBounds,
}

impl Limiter {
    /// Lower and upper bound for a run starting from `initial`, or `None` without a limiter.
    pub fn bounds<T: FloatScalar>(self, initial: &[T]) -> Option<(f64, f64)> {
        match self {
            Self::None => None,
            Self::Positivity => Some((0.0, f64::INFINITY)),
            Self::InitialBounds => Some(min_max(initial)),
        }
    }
}

impl Display for Limiter {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::None => "none",
            Self::Positivity => "positivity",
            Self::InitialBounds => "initial-bounds",
        })
    }
}

impl FromStr for Limiter {
    type Err = String;

    /// Accepts `none`, `positivity`, or `initial-bounds`.
    /// # Errors
    /// Returns an error for any other name.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "none" => Ok(Self::None),
            "positivity" => Ok(Self::Positivity),
            "initial-bounds" => Ok(Self::InitialBounds),
            other => Err(format!(
                "unknown limiter '{other}' (expected none, positivity, or initial-bounds)"
            )),
        }
    }
}

/// Newton takes a handful of steps; the bisection fallback halves the bracket each time.
const MAX_ITERATIONS: usize = 100;

fn min_max<T: FloatScalar>(values: &[T]) -> (f64, f64) {
    let (lo, hi) = values.iter().fold((values[0], values[0]), |(lo, hi), &v| {
        (lo.min(v), hi.max(v))
    });
    (lo.to_f64(), hi.to_f64())
}

/// Limits the nodal `values` of element `elem` to `[lo, hi]`, preserving the element's mass.
/// # Panics
/// Panics unless `values.len() == mesh.n_nodes_elem` and `elem < mesh.n_elems`.
pub fn limit_element<T: FloatScalar>(
    mesh: &CubedSphereMesh<T>,
    elem: usize,
    values: &mut [T],
    (lo, hi): (f64, f64),
) {
    assert_eq!(values.len(), mesh.n_nodes_elem);
    let (min, max) = min_max(values);
    if min >= lo && max <= hi {
        return;
    }

    let n = mesh.n_nodes_1d;
    let sqrt_g = &mesh.sqrt_g_f64[elem * n * n..(elem + 1) * n * n];
    let weight = |k: usize| mesh.weights_1d_f64[k / n] * mesh.weights_1d_f64[k % n] * sqrt_g[k];
    let (mut mass, mut area) = (0.0, 0.0);
    for (k, v) in values.iter().enumerate() {
        mass += weight(k) * v.to_f64();
        area += weight(k);
    }
    let mean = mass / area;
    if !(lo < mean && mean < hi) {
        values.fill(T::from_f64(mean));
        return;
    }

    // The minimizer is `clamp(phi + shift, lo, hi)` for the one shift that restores the mass.
    // The mass is piecewise linear and non-decreasing in the shift, so bracketed Newton steps
    // reach it after a few changes of the set of clamped nodes.
    let tolerance = 4.0 * f64::EPSILON * area * min.abs().max(max.abs());
    let (mut below, mut above) = (lo - max, hi - min);
    let mut shift = 0.0;
    for _ in 0..MAX_ITERATIONS {
        let (mut defect, mut free) = (mass, 0.0);
        for (k, v) in values.iter().enumerate() {
            let shifted = v.to_f64() + shift;
            defect -= weight(k) * shifted.clamp(lo, hi);
            if lo < shifted && shifted < hi {
                free += weight(k);
            }
        }
        if defect.abs() <= tolerance {
            break;
        }
        if defect > 0.0 {
            below = shift;
        } else {
            above = shift;
        }
        let newton = shift + defect / free;
        let next = if below < newton && newton < above {
            newton
        } else {
            0.5 * (below + above)
        };
        if next == shift {
            break;
        }
        shift = next;
    }
    for v in values {
        *v = T::from_f64((v.to_f64() + shift).clamp(lo, hi));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubesphere_core::MeshConfig;

    #[test]
    fn test_limiting_enforces_bounds_and_keeps_mass() {
        let mesh = CubedSphereMesh::<f64>::from_config(MeshConfig {
            radius: 2.0,
            num_elem_per_face: 2,
            poly_order: 5,
            ..MeshConfig::default()
        });
        let nn = mesh.n_nodes_elem;
        let original: Vec<f64> = (0..mesh.total_nodes)
            .map(|k| 0.5 + 0.7 * (k as f64 * 1.3).sin())
            .collect();
        for bounds in [(0.0, f64::INFINITY), (0.0, 1.0), (f64::NEG_INFINITY, 0.9)] {
            let mut field = original.clone();
            for (elem, values) in field.chunks_exact_mut(nn).enumerate() {
                limit_element(&mesh, elem, values, bounds);
            }
            assert_ne!(field, original);
            let (min, max) = min_max(&field);
            assert!(min >= bounds.0 - 1e-15 && max <= bounds.1 + 1e-15);
            let (m0, m1) = (mesh.integrate(&original), mesh.integrate(&field));
            assert!((m1 - m0).abs() < 1e-14 * m0.abs());
        }
    }

    #[test]
    fn test_elements_within_bounds_are_untouched_and_bad_means_flatten() {
        let mesh = CubedSphereMesh::<f64>::from_config(MeshConfig::default());
        let mut inside: Vec<f64> = (0..mesh.n_nodes_elem).map(|k| k as f64 * 0.01).collect();
        let before = inside.clone();
        limit_element(&mesh, 3, &mut inside, (0.0, 1.0));
        assert_eq!(inside, before);

        let mut negative = vec![-0.2; mesh.n_nodes_elem];
        negative[4] = 0.1;
        limit_element(&mesh, 3, &mut negative, (0.0, 1.0));
        let (min, max) = min_max(&negative);
        assert!(min < 0.0 && max - min < 1e-15);
    }
}
