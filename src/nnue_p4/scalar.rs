//! The reference kernels of P4-B, in scalar Rust: those of the P4 (whose integer SIMD rustc
//! does not know), and what every vector form must give to the bit.

use super::network::NNUEParams;
use super::*;

/// `dst = src + a - s`.
#[inline]
pub fn add_sub(
    dst: &mut [i16; L1_SIZE],
    src: &[i16; L1_SIZE],
    a: &[i8; L1_SIZE],
    s: &[i8; L1_SIZE],
) {
    for i in 0..L1_SIZE {
        dst[i] = src[i].wrapping_add(a[i] as i16 - s[i] as i16);
    }
}

/// `dst = src + a - s0 - s1`.
#[inline]
pub fn add_sub2(
    dst: &mut [i16; L1_SIZE],
    src: &[i16; L1_SIZE],
    a: &[i8; L1_SIZE],
    s0: &[i8; L1_SIZE],
    s1: &[i8; L1_SIZE],
) {
    for i in 0..L1_SIZE {
        dst[i] = src[i].wrapping_add(a[i] as i16 - s0[i] as i16 - s1[i] as i16);
    }
}

/// `v += row`.
#[inline]
pub fn add_row(v: &mut [i16; L1_SIZE], row: &[i8; L1_SIZE]) {
    for (d, &x) in v.iter_mut().zip(row) {
        *d = d.wrapping_add(x as i16);
    }
}

/// `v -= row`.
#[inline]
pub fn sub_row(v: &mut [i16; L1_SIZE], row: &[i8; L1_SIZE]) {
    for (d, &x) in v.iter_mut().zip(row) {
        *d = d.wrapping_sub(x as i16);
    }
}

/// Pairwise product within each perspective, the side to move's first: the two halves of
/// 128, clamped (the left one to 0..255, the right one to ..255), multiplied, shifted. At
/// most `(255 × 255) >> 9 = 127`.
pub fn activate(values: &[[i16; L1_SIZE]; 2], stm: Color) -> [u8; L1_SIZE] {
    let mut out = [0u8; L1_SIZE];
    let half = L1_SIZE / 2;
    for flip in 0..2 {
        let v = &values[stm.index() ^ flip];
        for i in 0..half {
            let left = v[i].clamp(0, FT_QUANT) as i32;
            let right = v[i + half].min(FT_QUANT) as i32;
            out[i + flip * half] = ((left * right) >> FT_SHIFT).clamp(0, 255) as u8;
        }
    }
    out
}

/// The head `stack` on the activated features: L1 skipping the groups of four zero inputs
/// (most of them), then L2 and L3. Unit 2^14, skip included.
pub fn forward(params: &NNUEParams, ft: &[u8; L1_SIZE], stack: usize) -> i32 {
    let mut l1 = params.l1_biases[stack];
    for (g, x) in ft.as_chunks::<4>().0.iter().enumerate() {
        if u32::from_ne_bytes(*x) == 0 {
            continue;
        }
        let x = x.map(i32::from);
        let w = params.l1_weights[stack][g].as_chunks::<4>().0;
        for (sum, w) in l1.iter_mut().zip(w) {
            *sum += dot4(x, w);
        }
    }
    let mut a1 = [0i32; A1_SIZE];
    for o in 0..L1_OUT {
        let x = l1[o] as i64;
        a1[o] = ((x * x) >> L1_SQR_SHIFT).min(HIDDEN_MAX as i64) as i32;
        a1[L1_OUT + o] = (l1[o] >> L1_SHIFT).clamp(0, HIDDEN_MAX);
    }
    let mut l2 = params.l2_biases[stack];
    for (g, x) in a1.as_chunks::<4>().0.iter().enumerate() {
        let w = params.l2_weights[stack][g].as_chunks::<4>().0;
        for (sum, w) in l2.iter_mut().zip(w) {
            *sum += dot4(*x, w);
        }
    }
    let mut out = params.l3_biases[stack];
    for (&a, &w) in a1.iter().zip(&params.l3_weights_a[stack]) {
        out += a * w as i32;
    }
    for j in 0..GATED {
        let g = (l2[j] >> L2_SHIFT).clamp(0, HIDDEN_MAX);
        let v = (l2[GATED + j] >> L2_SHIFT).clamp(-HIDDEN_MAX, HIDDEN_MAX);
        out += ((g * g * v) >> GATE_SHIFT) * params.l3_weights_h[stack][j];
    }
    out + l1[SKIP_POS] - l1[SKIP_NEG]
}

/// Four inputs by their four weights of one output.
#[inline(always)]
fn dot4(x: [i32; 4], w: &[i8; 4]) -> i32 {
    x[0] * w[0] as i32 + x[1] * w[1] as i32 + x[2] * w[2] as i32 + x[3] * w[3] as i32
}
