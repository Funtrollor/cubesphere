//! Initial fields and divergent wind of the standard test suite for transport on the sphere:
//! Lauritzen, Skamarock, Prather & Taylor (2012), Geosci. Model Dev. 5, 887-901,
//! <https://doi.org/10.5194/gmd-5-887-2012>. Equation numbers refer to that paper.
//!
//! Its non-divergent wind is [`crate::NairLauritzenFlow`] with the default parameters. All fields
//! have two features centered at `(5 pi / 6, 0)` and `(7 pi / 6, 0)`.

use std::f64::consts::PI;

use cubesphere_core::{great_circle_distance, lon_lat_wind_to_3d};
use serde::{Deserialize, Serialize};

use crate::initial::ScalarField;
use crate::wind::{SeparableWind, WindField};

const CENTERS: [f64; 2] = [5.0 * PI / 6.0, 7.0 * PI / 6.0];
/// Base radius of the bells and cylinders relative to the sphere radius.
const BASE_RADIUS: f64 = 0.5;
/// Value of the cosine bells and slotted cylinders outside the features.
const BACKGROUND: f64 = 0.1;

/// Two infinitely smooth hills, `0.95 exp(-5 d^2)` with the chordal distance `d / R` (Eq. 9).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct GaussianHills;

impl ScalarField for GaussianHills {
    fn name(&self) -> &'static str {
        "gaussian_hills"
    }

    fn eval(&self, lon: f64, lat: f64, _xyz: [f64; 3], _radius: f64) -> f64 {
        let hill = |center: f64| {
            let chord_squared = 2.0 - 2.0 * lat.cos() * (lon - center).cos();
            0.95 * (-5.0 * chord_squared).exp()
        };
        hill(CENTERS[0]) + hill(CENTERS[1])
    }
}

/// Two cosine bells of height `0.9` on a background of `0.1` (Eq. 11).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct CosineBells;

impl ScalarField for CosineBells {
    fn name(&self) -> &'static str {
        "cosine_bells"
    }

    fn eval(&self, lon: f64, lat: f64, _xyz: [f64; 3], _radius: f64) -> f64 {
        let bell = |center: f64| {
            let r = great_circle_distance(lon, lat, center, 0.0, 1.0);
            if r < BASE_RADIUS {
                0.45 * (1.0 + (PI * r / BASE_RADIUS).cos())
            } else {
                0.0
            }
        };
        BACKGROUND + bell(CENTERS[0]) + bell(CENTERS[1])
    }
}

/// The nonlinear tracer relation `psi(chi) = 0.9 - 0.8 chi^2` (Eq. 14).
pub fn correlation_function(chi: f64) -> f64 {
    0.9 - 0.8 * chi * chi
}

/// [`correlation_function`] of the [`CosineBells`] (Eq. 13).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct CorrelatedCosineBells;

impl ScalarField for CorrelatedCosineBells {
    fn name(&self) -> &'static str {
        "correlated_cosine_bells"
    }

    fn eval(&self, lon: f64, lat: f64, xyz: [f64; 3], radius: f64) -> f64 {
        correlation_function(CosineBells.eval(lon, lat, xyz, radius))
    }
}

/// Two cylinders of height `1` on a background of `0.1`, with slots opening to the north on the
/// first one and to the south on the second (Eq. 12).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct SlottedCylinders;

impl ScalarField for SlottedCylinders {
    fn name(&self) -> &'static str {
        "slotted_cylinders"
    }

    fn eval(&self, lon: f64, lat: f64, _xyz: [f64; 3], _radius: f64) -> f64 {
        for (center, slot_direction) in [(CENTERS[0], 1.0), (CENTERS[1], -1.0)] {
            if great_circle_distance(lon, lat, center, 0.0, 1.0) <= BASE_RADIUS {
                let dlon = (lon - center + PI).rem_euclid(2.0 * PI) - PI;
                let in_slot = dlon.abs() < BASE_RADIUS / 6.0
                    && slot_direction * lat >= -5.0 / 12.0 * BASE_RADIUS;
                return if in_slot { BACKGROUND } else { 1.0 };
            }
        }
        BACKGROUND
    }
}

/// Divergent, time-reversing deformational wind with background rotation (Eqs. 21 and 22).
///
/// With `lon' = lon - 2 pi t / T` and `k = 5 R / T`:
/// - `u_lon = -k sin^2(lon' / 2) sin(2 lat) cos^2(lat) cos(pi t / T) + (2 pi R / T) cos(lat)`
/// - `v_lat = (k / 2) sin(lon') cos^3(lat) cos(pi t / T)`
///
/// The solver transports densities. For a mixing ratio `q`, transport both the air density `rho`
/// and `rho q`, and divide; the two agree only for non-divergent winds.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DivergentFlow {
    /// Return period `T` (default `5.0`).
    pub period: f64,
}

impl Default for DivergentFlow {
    fn default() -> Self {
        Self { period: 5.0 }
    }
}

impl WindField for DivergentFlow {
    fn name(&self) -> &'static str {
        "divergent_deformational"
    }

    fn is_time_dependent(&self) -> bool {
        true
    }

    fn separable(&self) -> Option<&dyn SeparableWind> {
        Some(self)
    }

    fn velocity_3d(&self, t: f64, lon: f64, lat: f64, _xyz: [f64; 3], radius: f64) -> [f64; 3] {
        let k = 5.0 * radius / self.period;
        let lon_prime = lon - 2.0 * PI * t / self.period;
        let time_cos = (PI * t / self.period).cos();
        let cos_lat = lat.cos();
        let u_lon =
            -k * (0.5 * lon_prime).sin().powi(2) * (2.0 * lat).sin() * cos_lat.powi(2) * time_cos
                + 2.0 * PI * radius / self.period * cos_lat;
        let v_lat = 0.5 * k * lon_prime.sin() * cos_lat.powi(3) * time_cos;
        lon_lat_wind_to_3d(lon, lat, u_lon, v_lat)
    }

    fn max_physical_speed(&self, radius: f64) -> f64 {
        // |u'| <= k max(sin(2 lat) cos^2(lat)) < 0.65 k and |v'| <= 0.5 k.
        let k = 5.0 * radius / self.period;
        0.65_f64.hypot(0.5) * k + 2.0 * PI * radius / self.period
    }

    fn characteristic_period(&self, _radius: f64) -> f64 {
        self.period
    }
}

/// `sin^2(lon' / 2)` and `sin(lon')` expand into `{1, cos(2 pi t / T), sin(2 pi t / T)}`.
impl SeparableWind for DivergentFlow {
    fn n_modes(&self) -> usize {
        4
    }

    fn mode_velocity_3d(
        &self,
        mode: usize,
        lon: f64,
        lat: f64,
        _xyz: [f64; 3],
        radius: f64,
    ) -> [f64; 3] {
        let half_k = 2.5 * radius / self.period;
        let (s, c) = lon.sin_cos();
        let shear = half_k * (2.0 * lat).sin() * lat.cos().powi(2);
        let v = half_k * lat.cos().powi(3);
        let (u_lon, v_lat) = match mode {
            0 => (2.0 * PI * radius / self.period * lat.cos(), 0.0),
            1 => (-shear, 0.0),
            2 => (shear * c, v * s),
            3 => (shear * s, -v * c),
            _ => panic!("DivergentFlow has 4 modes, got index {mode}"),
        };
        lon_lat_wind_to_3d(lon, lat, u_lon, v_lat)
    }

    fn mode_coefficients(&self, t: f64, out: &mut [f64]) {
        let time_cos = (PI * t / self.period).cos();
        let (s, c) = (2.0 * PI * t / self.period).sin_cos();
        out.copy_from_slice(&[1.0, time_cos, time_cos * c, time_cos * s]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(field: &dyn ScalarField, lon: f64, lat: f64) -> f64 {
        field.eval(lon, lat, [0.0; 3], 1.0)
    }

    #[test]
    fn test_slotted_cylinders_shape() {
        let [c1, c2] = CENTERS;
        for (lon, lat, expected) in [
            (0.0, 0.0, 0.1),
            (c1, 0.0, 0.1),  // slot center
            (c1, 0.4, 0.1),  // open end of the first slot
            (c1, -0.4, 1.0), // closed end
            (c2, 0.4, 1.0),  // mirrored for the second cylinder
            (c2, -0.4, 0.1),
            (c1 + 0.1, 0.0, 1.0), // beside the slot
            (c2 - 2.0 * PI, 0.4, 1.0),
            (c1, 0.6, 0.1), // outside the radius
        ] {
            assert_eq!(
                at(&SlottedCylinders, lon, lat),
                expected,
                "lon={lon} lat={lat}"
            );
        }
    }

    #[test]
    fn test_smooth_fields_have_the_published_extrema() {
        for c in CENTERS {
            assert!((at(&CosineBells, c, 0.0) - 1.0).abs() < 1e-15);
            assert!((at(&CorrelatedCosineBells, c, 0.0) - 0.1).abs() < 1e-15);
            // Each hill adds the tail of the other one, a chord of 2 sin(pi / 6) = 1 away.
            let expected = 0.95 * (1.0 + (-5.0_f64).exp());
            assert!((at(&GaussianHills, c, 0.0) - expected).abs() < 1e-14);
        }
        assert_eq!(at(&CosineBells, 0.0, 0.0), 0.1);
        assert!((at(&CorrelatedCosineBells, 0.0, 0.0) - 0.892).abs() < 1e-15);
    }

    #[test]
    fn test_divergent_flow_modes_and_speed_bound() {
        let radius = 2.0;
        let flow = DivergentFlow::default();
        let mut coef = [0.0; 4];
        for t in [0.0, 0.41, 2.5, 3.9] {
            flow.mode_coefficients(t, &mut coef);
            for lat in [-1.5_f64, -0.5, 0.0, 0.5, 1.2] {
                for lon in [-3.0_f64, -1.1, 0.0, 0.7, 2.6] {
                    let direct = flow.velocity_3d(t, lon, lat, [0.0; 3], radius);
                    for (d, &expected) in direct.iter().enumerate() {
                        let sum: f64 = (0..4)
                            .map(|m| {
                                coef[m] * flow.mode_velocity_3d(m, lon, lat, [0.0; 3], radius)[d]
                            })
                            .sum();
                        assert!((sum - expected).abs() < 1e-13, "t={t} lon={lon} lat={lat}");
                    }
                    let speed = direct.iter().map(|v| v * v).sum::<f64>().sqrt();
                    assert!(speed <= flow.max_physical_speed(radius));
                }
            }
        }
    }
}
