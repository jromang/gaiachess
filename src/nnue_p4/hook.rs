//! A host's own kernels for P4-B (feature `embedded`): a host whose chip has vector
//! instructions rustc does not know (the ESP32-P4's PIE, for FemtoChess) installs function
//! pointers for the kernels it has ([`install`]). Every kernel it leaves out, and every kernel
//! before it installs any, is the one chosen at compile time (`scalar` on the P4: the
//! reference). Without a host's kernels, a build under `embedded` evaluates as one without it.
//!
//! The kernels a host may install are those the profile of an evaluation on the P4 shows (RV32
//! with Zba/Zbb/Zbs, per function under qemu: about 71% of a node in the head, 10% in the
//! accumulators' moves, 4% in the pairwise product, 1.5% in the refreshes from the Finny
//! table): the four row updates of the accumulators, and the output from both perspectives'
//! sums ([`Output`]: the pairwise product, then the head), one call per evaluation.
//!
//! A host's kernel gives the reference's results to the bit on everything a P4-B network reaches.
//! An accumulator holds the feature transformer's bias and the rows of at most 32 pieces, and at
//! most 64 rows on the way from one board to the next (a refresh from the Finny table removes then
//! adds the pieces that differ, kind by kind): within the int16 range for biases within ±24 575
//! (rows of ±128). The head's sums stay within the int32 range unless a bias lies within
//! 4 161 536 of its ends (256 products of 127 by ±128). Beyond, where the reference's wrapped
//! sums mean nothing, a host's vector arithmetic may saturate instead (FemtoChess's on the PIE
//! does). The host checks its kernels
//! (FemtoChess: its `pie-check` feature, on the board). Under `embedded`, the arrays the kernels
//! are given are 16-byte aligned, as 128-bit vector loads and stores need: the weights
//! (`NNUEParams`, `repr(C)` in the order of the file), the accumulator stack and the Finny table.
//! A host's kernel must still give the same results for arrays aligned only as their type is (it
//! may fall back to the reference for them).

use std::sync::atomic::{AtomicPtr, Ordering};

use super::network::NNUEParams;
use super::{L1_SIZE, compiled};
use crate::types::Color;

/// `dst = src + a - s`, as `scalar::add_sub`.
pub type AddSub = fn(&mut [i16; L1_SIZE], &[i16; L1_SIZE], &[i8; L1_SIZE], &[i8; L1_SIZE]);

/// `dst = src + a - s0 - s1`, as `scalar::add_sub2`.
pub type AddSub2 =
    fn(&mut [i16; L1_SIZE], &[i16; L1_SIZE], &[i8; L1_SIZE], &[i8; L1_SIZE], &[i8; L1_SIZE]);

/// `v += row` (`scalar::add_row`) or `v -= row` (`scalar::sub_row`).
pub type Row = fn(&mut [i16; L1_SIZE], &[i8; L1_SIZE]);

/// The output of the head `stack` from both perspectives' sums, the side to move's first:
/// `scalar::forward(params, &scalar::activate(values, stm), stack)`.
pub type Output = fn(&NNUEParams, &[[i16; L1_SIZE]; 2], Color, usize) -> i32;

/// The kernels a host provides; `None` for those it leaves to the reference.
#[derive(Clone, Copy, Debug, Default)]
pub struct Kernels {
    pub add_sub: Option<AddSub>,
    pub add_sub2: Option<AddSub2>,
    pub add_row: Option<Row>,
    pub sub_row: Option<Row>,
    pub output: Option<Output>,
}

/// The host's kernels; null until it installs some.
static INSTALLED: AtomicPtr<Kernels> = AtomicPtr::new(std::ptr::null_mut());

/// Installs a host's kernels (`None`: the reference's again): every evaluation from then on,
/// on every thread, runs them. A host does it once at start-up, before any search.
pub fn install(kernels: Option<&'static Kernels>) {
    let ptr = kernels.map_or(std::ptr::null_mut(), |k| {
        k as *const Kernels as *mut Kernels
    });
    INSTALLED.store(ptr, Ordering::Release);
}

/// The host's kernels, if it installed some.
#[inline]
pub fn installed() -> Option<&'static Kernels> {
    let ptr = INSTALLED.load(Ordering::Acquire);
    // SAFETY: a non-null pointer here comes from a `&'static Kernels` in `install`, never
    // written through.
    unsafe { ptr.as_ref() }
}

/// `dst = src + a - s`: the host's kernel, or the reference.
#[inline]
pub fn add_sub(
    dst: &mut [i16; L1_SIZE],
    src: &[i16; L1_SIZE],
    a: &[i8; L1_SIZE],
    s: &[i8; L1_SIZE],
) {
    match installed().and_then(|k| k.add_sub) {
        Some(kernel) => kernel(dst, src, a, s),
        None => compiled::add_sub(dst, src, a, s),
    }
}

/// `dst = src + a - s0 - s1`: the host's kernel, or the reference.
#[inline]
pub fn add_sub2(
    dst: &mut [i16; L1_SIZE],
    src: &[i16; L1_SIZE],
    a: &[i8; L1_SIZE],
    s0: &[i8; L1_SIZE],
    s1: &[i8; L1_SIZE],
) {
    match installed().and_then(|k| k.add_sub2) {
        Some(kernel) => kernel(dst, src, a, s0, s1),
        None => compiled::add_sub2(dst, src, a, s0, s1),
    }
}

/// `v += row`: the host's kernel, or the reference.
#[inline]
pub fn add_row(v: &mut [i16; L1_SIZE], row: &[i8; L1_SIZE]) {
    match installed().and_then(|k| k.add_row) {
        Some(kernel) => kernel(v, row),
        None => compiled::add_row(v, row),
    }
}

/// `v -= row`: the host's kernel, or the reference.
#[inline]
pub fn sub_row(v: &mut [i16; L1_SIZE], row: &[i8; L1_SIZE]) {
    match installed().and_then(|k| k.sub_row) {
        Some(kernel) => kernel(v, row),
        None => compiled::sub_row(v, row),
    }
}

/// The head `stack`'s output from both perspectives' sums, the side to move's first: the
/// host's kernel, or the reference's pairwise product and head.
#[inline]
pub fn output(params: &NNUEParams, values: &[[i16; L1_SIZE]; 2], stm: Color, stack: usize) -> i32 {
    debug_assert!(stack < super::STACKS);
    match installed().and_then(|k| k.output) {
        Some(kernel) => kernel(params, values, stm, stack),
        None => compiled::forward(params, &compiled::activate(values, stm), stack),
    }
}
