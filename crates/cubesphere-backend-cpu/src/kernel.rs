//! Single-element RHS kernel, specialized on the node count and the CPU's vector instructions.
//!
//! With the contravariant mass fluxes `G^a = J u^a`, `G^b = J u^b`, the split-form volume term is
//!
//! `-(h/J) [D_a(G^a phi) + D_b(G^b phi) + G^a D_a phi + G^b D_b phi] - phi (h/J) [D_a G^a + D_b G^b]`
//!
//! with `h = map_factor / 2`. The last bracket does not depend on `phi`, so steady winds pass it in
//! precomputed.

// The loops follow the tensor index notation `[j][i]` with `m` as the summation index.
#![allow(clippy::needless_range_loop)]

use cubesphere_core::FloatScalar;

/// Mesh-wide operator data shared by every element.
pub(crate) struct Operators<T> {
    /// Nodes per direction, `p + 1`.
    pub n: usize,
    /// Row-major differentiation matrix `D[i][m]`.
    pub d: Vec<T>,
    /// Its transpose, so derivatives along a row are unit-stride updates.
    pub d_transposed: Vec<T>,
    /// `map_factor / 2`.
    pub half_map: T,
    /// Inverse quadrature weight at an element edge.
    pub inv_w_edge: T,
    /// Alpha-flux upwind weight.
    pub upwind_weight: T,
}

/// Nodal inputs of one element; every slice has `n * n` entries except `q_out`.
pub(crate) struct ElementInput<'a, T> {
    pub phi: &'a [T],
    pub g_a: &'a [T],
    pub g_b: &'a [T],
    pub inv_j: &'a [T],
    /// `(h/J) (D_a G^a + D_b G^b)`, or `None` to compute it here.
    pub divergence: Option<&'a [T]>,
    /// Neighbor traces, `n` values per side in West, East, South, North order.
    pub q_out: &'a [T],
}

/// Reusable per-task work arrays of the kernel.
pub(crate) struct Work<T> {
    f_a: Vec<T>,
    f_b: Vec<T>,
}

impl<T: FloatScalar> Work<T> {
    pub fn new(n: usize) -> Self {
        Self {
            f_a: vec![T::ZERO; n * n],
            f_b: vec![T::ZERO; n * n],
        }
    }
}

/// Instruction set selected once at backend construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Simd {
    Portable,
    #[cfg(target_arch = "x86_64")]
    Avx2Fma,
}

impl Simd {
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return Self::Avx2Fma;
        }
        Self::Portable
    }
}

/// Fused multiply-add is part of the baseline instruction set on these targets.
const BASELINE_FMA: bool = cfg!(any(target_arch = "aarch64", target_feature = "fma"));

/// Defines `$name`, which runs `$body` compiled for the instruction set in `simd`. `$body` must be
/// `#[inline(always)]` so that it inherits the enabled target features.
macro_rules! multiversion {
    ($(#[$doc:meta])* $name:ident => $body:ident($($arg:ident: $ty:ty),* $(,)?)) => {
        $(#[$doc])*
        #[inline]
        pub(crate) fn $name<T: FloatScalar>(simd: Simd, $($arg: $ty),*) {
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx2,fma")]
            fn avx2<T: FloatScalar>($($arg: $ty),*) {
                $body::<T, true>($($arg),*);
            }
            match simd {
                Simd::Portable => $body::<T, BASELINE_FMA>($($arg),*),
                // SAFETY: `Simd::detect` returns this variant only if the CPU has AVX2 and FMA.
                #[cfg(target_arch = "x86_64")]
                Simd::Avx2Fma => unsafe { avx2($($arg),*) },
            }
        }
    };
}

multiversion! {
    /// Writes the semi-discrete RHS of one element into `out`.
    element_rhs => dispatch(
        op: &Operators<T>,
        input: &ElementInput<'_, T>,
        work: &mut Work<T>,
        out: &mut [T],
    )
}

multiversion! {
    /// Low-storage RK update of one element for `coef = (a, b, dt)`:
    /// `du = a du + dt rhs`, `next = phi + b du`.
    stage_update => stage_update_impl(
        coef: (T, T, T),
        rhs: &[T],
        phi: &[T],
        du: &mut [T],
        next: &mut [T],
    )
}

multiversion! {
    /// `out += c * mode`, the recombination step of separable winds.
    add_scaled => add_scaled_impl(c: T, mode: &[T], out: &mut [T])
}

#[inline(always)]
fn stage_update_impl<T: FloatScalar, const FMA: bool>(
    (a, b, dt): (T, T, T),
    rhs: &[T],
    phi: &[T],
    du: &mut [T],
    next: &mut [T],
) {
    for (((next, du), &rhs), &phi) in next.iter_mut().zip(du).zip(rhs).zip(phi) {
        *du = madd::<T, FMA>(a * *du, dt, rhs);
        *next = madd::<T, FMA>(phi, b, *du);
    }
}

#[inline(always)]
fn add_scaled_impl<T: FloatScalar, const FMA: bool>(c: T, mode: &[T], out: &mut [T]) {
    for (out, &m) in out.iter_mut().zip(mode) {
        *out = madd::<T, FMA>(*out, c, m);
    }
}

/// Largest supported number of nodes per direction.
pub(crate) const MAX_NODES_1D: usize = 512;

/// Passes the node count as a literal so the compiler can unroll and vectorize common orders.
#[inline(always)]
fn dispatch<T: FloatScalar, const FMA: bool>(
    op: &Operators<T>,
    input: &ElementInput<'_, T>,
    work: &mut Work<T>,
    out: &mut [T],
) {
    macro_rules! specialize {
        ($($n:literal)*) => {
            match op.n {
                $($n => kernel::<T, FMA, $n>($n, op, input, work, out),)*
                n if n <= 32 => kernel::<T, FMA, 32>(n, op, input, work, out),
                n => kernel::<T, FMA, MAX_NODES_1D>(n, op, input, work, out),
            }
        };
    }
    specialize!(2 3 4 5 6 7 8 9 10 11 12 13)
}

/// `acc + a * b`, fused when `FMA` is set.
#[inline(always)]
fn madd<T: FloatScalar, const FMA: bool>(acc: T, a: T, b: T) -> T {
    if FMA {
        a.mul_add(b, acc)
    } else {
        acc + a * b
    }
}

/// `CAP >= n` sizes the line accumulators. They are local arrays, not slices of `Work`, because
/// only then can the compiler prove they do not alias the inputs and keep them in registers.
#[inline(always)]
fn kernel<T: FloatScalar, const FMA: bool, const CAP: usize>(
    n: usize,
    op: &Operators<T>,
    input: &ElementInput<'_, T>,
    work: &mut Work<T>,
    out: &mut [T],
) {
    let nn = n * n;
    let (d, dt) = (&op.d[..nn], &op.d_transposed[..nn]);
    let (phi, g_a, g_b, inv_j) = (
        &input.phi[..nn],
        &input.g_a[..nn],
        &input.g_b[..nn],
        &input.inv_j[..nn],
    );
    let out = &mut out[..nn];
    let (f_a, f_b) = (&mut work.f_a[..nn], &mut work.f_b[..nn]);
    let minus_h = -op.half_map;

    for k in 0..nn {
        f_a[k] = g_a[k] * phi[k];
        f_b[k] = g_b[k] * phi[k];
    }

    for j in 0..n {
        let row = j * n;

        // d/d(alpha) along row j
        let mut l0 = [T::ZERO; CAP];
        let mut l1 = [T::ZERO; CAP];
        for m in 0..n {
            let (f, q) = (f_a[row + m], phi[row + m]);
            for i in 0..n {
                let c = dt[m * n + i];
                l0[i] = madd::<T, FMA>(l0[i], c, f);
                l1[i] = madd::<T, FMA>(l1[i], c, q);
            }
        }
        for i in 0..n {
            out[row + i] = madd::<T, FMA>(l0[i], g_a[row + i], l1[i]);
        }

        // d/d(beta) for row j
        let mut l0 = [T::ZERO; CAP];
        let mut l1 = [T::ZERO; CAP];
        for m in 0..n {
            let c = d[row + m];
            for i in 0..n {
                l0[i] = madd::<T, FMA>(l0[i], c, f_b[m * n + i]);
                l1[i] = madd::<T, FMA>(l1[i], c, phi[m * n + i]);
            }
        }
        for i in 0..n {
            let k = row + i;
            let sum = madd::<T, FMA>(out[k] + l0[i], g_b[k], l1[i]);
            out[k] = minus_h * inv_j[k] * sum;
        }

        match input.divergence {
            Some(div) => {
                let div = &div[..nn];
                for i in 0..n {
                    let k = row + i;
                    out[k] = madd::<T, FMA>(out[k], -phi[k], div[k]);
                }
            }
            None => {
                let mut l2 = [T::ZERO; CAP];
                for m in 0..n {
                    let (c, g) = (d[row + m], g_a[row + m]);
                    for i in 0..n {
                        l2[i] = madd::<T, FMA>(l2[i], dt[m * n + i], g);
                        l2[i] = madd::<T, FMA>(l2[i], c, g_b[m * n + i]);
                    }
                }
                for i in 0..n {
                    let k = row + i;
                    out[k] = madd::<T, FMA>(out[k], minus_h * inv_j[k] * phi[k], l2[i]);
                }
            }
        }
    }

    // Conservative alpha-flux SAT penalty: -1/2 (vn - alpha |vn|) (q_out - q_in) / w
    let half_inv_w = T::HALF * op.inv_w_edge;
    let mut edge = |side: usize, first: usize, stride: usize, sign: T, g: &[T]| {
        let q_out = &input.q_out[side * n..(side + 1) * n];
        for m in 0..n {
            let k = first + m * stride;
            let vn = sign * g[k] * inv_j[k];
            let switch = half_inv_w * (vn - op.upwind_weight * vn.abs());
            out[k] -= switch * (q_out[m] - phi[k]);
        }
    };
    edge(0, 0, n, -T::ONE, g_a);
    edge(1, n - 1, n, T::ONE, g_a);
    edge(2, 0, 1, -T::ONE, g_b);
    edge(3, nn - n, 1, T::ONE, g_b);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On x86-64 with AVX2 the public API never reaches the portable build, so test it here.
    #[test]
    fn test_portable_and_detected_kernels_agree() {
        for n in [2, 5, 9, 17, 40] {
            let nn = n * n;
            let wave = |shift: f64, len: usize| -> Vec<f64> {
                (0..len)
                    .map(|k| 1.5 + (k as f64 * 0.7 + shift).sin())
                    .collect()
            };
            let d = wave(0.1, nn);
            let op = Operators {
                n,
                d_transposed: (0..nn).map(|k| d[(k % n) * n + k / n]).collect(),
                d,
                half_map: 0.7,
                inv_w_edge: 3.0,
                upwind_weight: 0.4,
            };
            let (phi, g_a, g_b) = (wave(1.0, nn), wave(2.0, nn), wave(3.0, nn));
            let (inv_j, div, q_out) = (wave(4.0, nn), wave(5.0, nn), wave(6.0, 4 * n));
            for divergence in [None, Some(div.as_slice())] {
                let input = ElementInput {
                    phi: &phi,
                    g_a: &g_a,
                    g_b: &g_b,
                    inv_j: &inv_j,
                    divergence,
                    q_out: &q_out,
                };
                let run = |simd| {
                    let mut out = vec![0.0; nn];
                    element_rhs(simd, &op, &input, &mut Work::new(n), &mut out);
                    out
                };
                for (a, b) in run(Simd::Portable).iter().zip(run(Simd::detect())) {
                    assert!(
                        (a - b).abs() < 1e-12 * a.abs().max(1.0),
                        "n={n}: {a} vs {b}"
                    );
                }
            }
        }
    }
}
