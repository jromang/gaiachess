//! AVX2 kernels of P4-B, for the matches between its networks on a PC: the results of
//! `scalar` to the bit (tests), every sum in i32 and every product exact. `vpdpbusd` when
//! the target has AVX-VNNI, `maddubs` + `madd` otherwise.
//!
//! What lets `maddubs` stay exact: the inputs of L1, L2 and L3 are at most 127 (the pairwise
//! product, `(255 × 255) >> 9`, and `HIDDEN_MAX`), so the pairs it adds in i16 never pass
//! `2 × 127 × 128 = 32 512`.
//!
//! Safety: the module is built only when the whole build enables AVX2 (`mod.rs`), and the
//! VNNI intrinsic only when it enables AVX-VNNI, the one requirement of the intrinsics
//! called in the `unsafe` blocks below; the loads and stores take their bytes from arrays
//! of the right size.

use std::arch::x86_64::*;

use super::network::NNUEParams;
use super::*;

// The register counts below are written for these sizes.
const _: () = assert!(L1_SIZE == 256 && L1_OUT == 32 && A1_SIZE == 64);
const _: () = assert!(L2_OUT == 64 && GATED == 32 && SKIP_POS == 30 && SKIP_NEG == 31);
// The left half shifted for `mulhi` stays an i16.
const _: () = assert!((FT_QUANT as i32) << (16 - FT_SHIFT) <= i16::MAX as i32);

// ============================================================
// Loads and stores: the array types give the 32 bytes
// ============================================================

#[inline(always)]
fn load_i8(x: &[i8; 32]) -> __m256i {
    // SAFETY: AVX2 (module doc); 32 bytes, read unaligned.
    unsafe { _mm256_loadu_si256(x.as_ptr().cast()) }
}

#[inline(always)]
fn load_u8(x: &[u8; 32]) -> __m256i {
    // SAFETY: AVX2 (module doc); 32 bytes, read unaligned.
    unsafe { _mm256_loadu_si256(x.as_ptr().cast()) }
}

#[inline(always)]
fn store_u8(x: &mut [u8; 32], v: __m256i) {
    // SAFETY: AVX2 (module doc); 32 bytes, written unaligned.
    unsafe { _mm256_storeu_si256(x.as_mut_ptr().cast(), v) }
}

#[inline(always)]
fn load_i16(x: &[i16; 16]) -> __m256i {
    // SAFETY: AVX2 (module doc); 32 bytes, read unaligned.
    unsafe { _mm256_loadu_si256(x.as_ptr().cast()) }
}

#[inline(always)]
fn store_i16(x: &mut [i16; 16], v: __m256i) {
    // SAFETY: AVX2 (module doc); 32 bytes, written unaligned.
    unsafe { _mm256_storeu_si256(x.as_mut_ptr().cast(), v) }
}

#[inline(always)]
fn load_i32(x: &[i32; 8]) -> __m256i {
    // SAFETY: AVX2 (module doc); 32 bytes, read unaligned.
    unsafe { _mm256_loadu_si256(x.as_ptr().cast()) }
}

#[inline(always)]
fn store_i32(x: &mut [i32; 8], v: __m256i) {
    // SAFETY: AVX2 (module doc); 32 bytes, written unaligned.
    unsafe { _mm256_storeu_si256(x.as_mut_ptr().cast(), v) }
}

/// Sixteen weights of a feature-transformer row, as i16.
#[inline(always)]
fn widen(x: &[i8; 16]) -> __m256i {
    // SAFETY: AVX2 (module doc); 16 bytes, read unaligned.
    unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(x.as_ptr().cast())) }
}

// ============================================================
// Accumulators
// ============================================================

/// `dst = src + a - s`.
#[inline]
pub fn add_sub(
    dst: &mut [i16; L1_SIZE],
    src: &[i16; L1_SIZE],
    a: &[i8; L1_SIZE],
    s: &[i8; L1_SIZE],
) {
    let (a, s) = (a.as_chunks::<16>().0, s.as_chunks::<16>().0);
    let (dst, src) = (dst.as_chunks_mut::<16>().0, src.as_chunks::<16>().0);
    for i in 0..L1_SIZE / 16 {
        // SAFETY: AVX2 (module doc).
        let sum = unsafe {
            let d = _mm256_sub_epi16(widen(&a[i]), widen(&s[i]));
            _mm256_add_epi16(load_i16(&src[i]), d)
        };
        store_i16(&mut dst[i], sum);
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
    let (a, s0, s1) = (
        a.as_chunks::<16>().0,
        s0.as_chunks::<16>().0,
        s1.as_chunks::<16>().0,
    );
    let (dst, src) = (dst.as_chunks_mut::<16>().0, src.as_chunks::<16>().0);
    for i in 0..L1_SIZE / 16 {
        // SAFETY: AVX2 (module doc).
        let sum = unsafe {
            let d = _mm256_sub_epi16(_mm256_sub_epi16(widen(&a[i]), widen(&s0[i])), widen(&s1[i]));
            _mm256_add_epi16(load_i16(&src[i]), d)
        };
        store_i16(&mut dst[i], sum);
    }
}

/// `v += row`.
#[inline]
pub fn add_row(v: &mut [i16; L1_SIZE], row: &[i8; L1_SIZE]) {
    for (v, r) in v
        .as_chunks_mut::<16>()
        .0
        .iter_mut()
        .zip(row.as_chunks::<16>().0)
    {
        // SAFETY: AVX2 (module doc).
        let sum = unsafe { _mm256_add_epi16(load_i16(v), widen(r)) };
        store_i16(v, sum);
    }
}

/// `v -= row`.
#[inline]
pub fn sub_row(v: &mut [i16; L1_SIZE], row: &[i8; L1_SIZE]) {
    for (v, r) in v
        .as_chunks_mut::<16>()
        .0
        .iter_mut()
        .zip(row.as_chunks::<16>().0)
    {
        // SAFETY: AVX2 (module doc).
        let sum = unsafe { _mm256_sub_epi16(load_i16(v), widen(r)) };
        store_i16(v, sum);
    }
}

// ============================================================
// Forward pass
// ============================================================

/// The pairwise product (see `scalar::activate`). `mulhi(left << 7, right)` is
/// `(left × right) >> 9`, floored as the scalar shift is; `packus` clamps to 0..255.
pub fn activate(values: &[[i16; L1_SIZE]; 2], stm: Color) -> [u8; L1_SIZE] {
    let mut out = [0u8; L1_SIZE];
    let half = L1_SIZE / 2;
    for (flip, out) in out
        .as_chunks_mut::<{ L1_SIZE / 2 }>()
        .0
        .iter_mut()
        .enumerate()
    {
        let v = values[stm.index() ^ flip].as_chunks::<16>().0;
        // SAFETY: AVX2 (module doc).
        let product = |i: usize| unsafe {
            let left = _mm256_max_epi16(load_i16(&v[i]), _mm256_setzero_si256());
            let left = _mm256_min_epi16(left, _mm256_set1_epi16(FT_QUANT));
            let right = _mm256_min_epi16(load_i16(&v[i + half / 16]), _mm256_set1_epi16(FT_QUANT));
            _mm256_mulhi_epi16(_mm256_slli_epi16::<{ 16 - FT_SHIFT }>(left), right)
        };
        for (k, out) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            // `packus` takes the two registers lane by lane: the 64-bit quarters back in order.
            // SAFETY: AVX2 (module doc).
            let bytes = unsafe {
                let bytes = _mm256_packus_epi16(product(2 * k), product(2 * k + 1));
                _mm256_permute4x64_epi64::<0b11_01_10_00>(bytes)
            };
            store_u8(out, bytes);
        }
    }
    out
}

/// `sum` plus, in each i32 lane, the four products of its `u8` inputs by its `i8` weights.
/// Exact for inputs up to 127 (module doc).
#[inline(always)]
fn dpbusd(sum: __m256i, x: __m256i, w: __m256i) -> __m256i {
    // SAFETY: AVX2, and AVX-VNNI for `vpdpbusd` (module doc).
    unsafe {
        #[cfg(target_feature = "avxvnni")]
        {
            _mm256_dpbusd_avx_epi32(sum, x, w)
        }
        #[cfg(not(target_feature = "avxvnni"))]
        {
            let pairs = _mm256_maddubs_epi16(x, w);
            _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)))
        }
    }
}

/// The four bytes of a group, in every i32 lane.
#[inline(always)]
fn broadcast(x: [u8; 4]) -> __m256i {
    // SAFETY: AVX2 (module doc).
    unsafe { _mm256_set1_epi32(i32::from_ne_bytes(x)) }
}

/// The 32 outputs of L1 for the group of four inputs `g`, added to `sums`.
#[inline(always)]
fn add_group(
    sums: &mut [__m256i; 4],
    ft: &[[u8; 4]],
    weights: &[[i8; L1_OUT * 4]; L1_SIZE / 4],
    g: usize,
) {
    let x = broadcast(ft[g]);
    for (sum, w) in sums.iter_mut().zip(weights[g].as_chunks::<32>().0) {
        *sum = dpbusd(*sum, x, load_i8(w));
    }
}

/// 32 i32 between 0 and 127, as bytes in order.
#[inline(always)]
fn bytes(v: &[__m256i; 4]) -> __m256i {
    // `packs` then `packus` interleave the 128-bit lanes: dwords 0, 4, 1, 5… hold the bytes
    // 0-3, 4-7, 8-11, 12-15…
    // SAFETY: AVX2 (module doc).
    unsafe {
        let low = _mm256_packs_epi32(v[0], v[1]);
        let high = _mm256_packs_epi32(v[2], v[3]);
        let b = _mm256_packus_epi16(low, high);
        _mm256_permutevar8x32_epi32(b, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7))
    }
}

#[inline(always)]
fn clamp_i32(x: __m256i, min: i32, max: i32) -> __m256i {
    // SAFETY: AVX2 (module doc).
    unsafe {
        _mm256_min_epi32(
            _mm256_max_epi32(x, _mm256_set1_epi32(min)),
            _mm256_set1_epi32(max),
        )
    }
}

#[inline(always)]
fn add_i32(a: __m256i, b: __m256i) -> __m256i {
    // SAFETY: AVX2 (module doc).
    unsafe { _mm256_add_epi32(a, b) }
}

#[inline(always)]
fn horizontal_sum(x: __m256i) -> i32 {
    // SAFETY: AVX2 (module doc).
    unsafe {
        let s = _mm_add_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256::<1>(x));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b01_00_11_10>(s));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s));
        _mm_cvtsi128_si32(s)
    }
}

/// One bit per group of four inputs that are not all zero.
#[inline(always)]
fn nonzero_groups(ft: &[u8; L1_SIZE]) -> u64 {
    let mut nonzero = 0u64;
    for (c, chunk) in ft.as_chunks::<32>().0.iter().enumerate() {
        // SAFETY: AVX2 (module doc).
        let zero = unsafe {
            let zero = _mm256_cmpeq_epi32(load_u8(chunk), _mm256_setzero_si256());
            _mm256_movemask_ps(_mm256_castsi256_ps(zero)) as u64
        };
        nonzero |= (!zero & 0xff) << (8 * c);
    }
    nonzero
}

/// The head `stack` (see `scalar::forward`): L1 over the list of the groups of four inputs
/// that are not all zero, then L2 and L3, in registers. `ft` at most 127.
pub fn forward(params: &NNUEParams, ft: &[u8; L1_SIZE], stack: usize) -> i32 {
    debug_assert!(ft.iter().all(|&x| x <= 127), "forward: an input above 127");
    // SAFETY: AVX2 (module doc).
    let zero = unsafe { _mm256_setzero_si256() };

    // L1: two sets of sums take the groups in turn, twice the independent chains for the
    // latency of `vpdpbusd`.
    let mut nonzero = nonzero_groups(ft);
    let groups = ft.as_chunks::<4>().0;
    let weights = &params.l1_weights[stack];
    let biases = params.l1_biases[stack].as_chunks::<8>().0;
    let mut a: [__m256i; 4] = std::array::from_fn(|k| load_i32(&biases[k]));
    let mut b = [zero; 4];
    while nonzero != 0 {
        add_group(&mut a, groups, weights, nonzero.trailing_zeros() as usize);
        nonzero &= nonzero - 1;
        if nonzero == 0 {
            break;
        }
        add_group(&mut b, groups, weights, nonzero.trailing_zeros() as usize);
        nonzero &= nonzero - 1;
    }
    let l1: [__m256i; 4] = std::array::from_fn(|k| add_i32(a[k], b[k]));
    let mut l1_out = [0i32; L1_OUT];
    for (out, &v) in l1_out.as_chunks_mut::<8>().0.iter_mut().zip(&l1) {
        store_i32(out, v);
    }

    // Activations, 0..=127: squared, then linear. Beyond ±32 767 the square passes 127 << 21
    // either way: clamped there, it fits an i32.
    let squared: [__m256i; 4] = std::array::from_fn(|k| {
        let x = clamp_i32(l1[k], -32767, 32767);
        // SAFETY: AVX2 (module doc).
        let sq = unsafe { _mm256_srai_epi32::<L1_SQR_SHIFT>(_mm256_mullo_epi32(x, x)) };
        clamp_i32(sq, 0, HIDDEN_MAX)
    });
    let linear: [__m256i; 4] = std::array::from_fn(|k| {
        // SAFETY: AVX2 (module doc).
        let x = unsafe { _mm256_srai_epi32::<L1_SHIFT>(l1[k]) };
        clamp_i32(x, 0, HIDDEN_MAX)
    });
    let (squared, linear) = (bytes(&squared), bytes(&linear));
    let mut a1 = [0u8; A1_SIZE];
    let [low, high] = a1.as_chunks_mut::<32>().0 else {
        unreachable!()
    };
    store_u8(low, squared);
    store_u8(high, linear);

    // L2: every group of four activations.
    let weights = &params.l2_weights[stack];
    let biases = params.l2_biases[stack].as_chunks::<8>().0;
    let mut l2: [__m256i; 8] = std::array::from_fn(|k| load_i32(&biases[k]));
    for (x, w) in a1.as_chunks::<4>().0.iter().zip(weights) {
        let x = broadcast(*x);
        for (sum, w) in l2.iter_mut().zip(w.as_chunks::<32>().0) {
            *sum = dpbusd(*sum, x, load_i8(w));
        }
    }

    // L3: the activations of L1, then the gated ones of L2.
    let [wa_low, wa_high] = params.l3_weights_a[stack].as_chunks::<32>().0 else {
        unreachable!()
    };
    let total = dpbusd(zero, squared, load_i8(wa_low));
    let mut total = dpbusd(total, linear, load_i8(wa_high));
    for (k, w) in params.l3_weights_h[stack]
        .as_chunks::<8>()
        .0
        .iter()
        .enumerate()
    {
        // SAFETY: AVX2 (module doc).
        let (g, v) = unsafe {
            (
                _mm256_srai_epi32::<L2_SHIFT>(l2[k]),
                _mm256_srai_epi32::<L2_SHIFT>(l2[GATED / 8 + k]),
            )
        };
        let (g, v) = (
            clamp_i32(g, 0, HIDDEN_MAX),
            clamp_i32(v, -HIDDEN_MAX, HIDDEN_MAX),
        );
        // SAFETY: AVX2 (module doc).
        let term = unsafe {
            let gated =
                _mm256_srai_epi32::<GATE_SHIFT>(_mm256_mullo_epi32(_mm256_mullo_epi32(g, g), v));
            _mm256_mullo_epi32(gated, load_i32(w))
        };
        total = add_i32(total, term);
    }
    params.l3_biases[stack] + horizontal_sum(total) + l1_out[SKIP_POS] - l1_out[SKIP_NEG]
}
