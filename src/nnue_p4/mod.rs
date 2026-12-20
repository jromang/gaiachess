//! GaiaNet P4-B: the network of the ESP32-P4 build (feature `nnue-p4`), in place of
//! GaiaNet-T9 (`crate::nnue`). The search reaches whichever is built through `crate::net`.
//!
//! Architecture (from the design study of the ESP32-P4 network, 2026-12-13):
//! - inputs: 16 mirrored king buckets × 768 piece-square features (Chess768's twelve planes,
//!   no queen states), no threats, no pawn pairs;
//! - feature transformer: 256 per perspective, i8 weights, i16 accumulators;
//! - head: T7's, scaled down. Pairwise product within each perspective (256 → 128, both
//!   perspectives side to move first: 256 bytes), L1 256 → 32 with the skip output, squared
//!   and linear activations (64), L2 64 → 64 gated into 32, L3 96 → 1. One head per band of
//!   material, 8 bands of 4 pieces. Same quantization as T7.
//!
//! About 3.2 MB of weights; a search reads the two blocks of the kings' buckets, 2 × 192 KB.
//! The kernels (accumulator rows, pairwise product, head) are those of `scalar`, plain Rust:
//! the P4's, and the reference for its integer SIMD; a PC build with AVX2 takes those of
//! `avx2`, the same results to the bit, for the matches between networks. Under `embedded`, a
//! host may install its own ([`hook`]: FemtoChess's on the P4's PIE), the same results to the
//! bit again.

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
pub mod avx2;
pub mod features;
#[cfg(feature = "embedded")]
pub mod hook;
pub mod integrity;
pub mod network;
pub mod scalar;

/// The kernels chosen at compile time.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use avx2 as compiled;
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
use scalar as compiled;

/// The kernels of this build: under `embedded`, a host's where it installed some ([`hook`]),
/// else those chosen at compile time.
#[cfg(not(feature = "embedded"))]
use compiled as kernels;
#[cfg(feature = "embedded")]
use hook as kernels;

pub use compiled::{activate, forward};

use crate::bitboard;
use crate::position::Position;
use crate::types::{
    Color, MAX_PLY, MT_CASTLING, MT_EN_PASSANT, MT_PROMOTION, Move, Piece, PieceType, Square,
};

use network::NNUEParams;

// ============================================================
// Dimensions and quantization
// ============================================================

/// King buckets per perspective, after mirroring.
pub const KING_BUCKET_COUNT: usize = 16;
/// Piece-square features per king bucket: 12 planes × 64 squares.
pub const PSQ_PER_BLOCK: usize = 12 * 64;
/// Piece-square features.
pub const PSQ_SIZE: usize = KING_BUCKET_COUNT * PSQ_PER_BLOCK;
/// Accumulator width per perspective, and the L1 input width (two halves of 128 after the
/// pairwise product).
pub const L1_SIZE: usize = 256;
/// L1 outputs, the last two of which are the skip to the output.
pub const L1_OUT: usize = 32;
/// L1 activations: squared then linear.
pub const A1_SIZE: usize = 2 * L1_OUT;
/// L2 outputs: gates then values.
pub const L2_OUT: usize = 64;
/// Gated L2 activations.
pub const GATED: usize = L2_OUT / 2;
/// L3 inputs.
pub const L3_IN: usize = A1_SIZE + GATED;
/// Pieces per band of material: one head per band.
pub const STACK_BAND: usize = 4;
/// Heads: 2 to 32 pieces in bands of 4.
pub const STACKS: usize = 32 / STACK_BAND;
/// The L1 outputs added and subtracted straight into the output.
pub const SKIP_POS: usize = L1_OUT - 2;
pub const SKIP_NEG: usize = L1_OUT - 1;
/// Accumulator clamp before the pairwise product.
pub const FT_QUANT: i16 = 255;
/// Shift of the pairwise product.
pub const FT_SHIFT: i32 = 9;
/// Clamp of the hidden activations.
pub const HIDDEN_MAX: i32 = 127;
/// Shift of L1's linear activation.
pub const L1_SHIFT: i32 = 7;
/// Shift of L1's squared activation.
pub const L1_SQR_SHIFT: i32 = 21;
/// Shift of L2's activations.
pub const L2_SHIFT: i32 = 6;
/// Shift of the gate product.
pub const GATE_SHIFT: i32 = 14;
/// One unit of output.
pub const OUTPUT_ONE: i64 = 1 << 14;
/// Default centipawns per [`OUTPUT_ONE`], when the network declares none.
pub const NETWORK_SCALE: i32 = 287;

// ============================================================
// The engine's interface (the same as `crate::nnue`'s)
// ============================================================

/// A copy of the weights per NUMA node: P4-B keeps one.
pub fn replicate(_config: Option<&crate::numa::NumaConfig>) {}

/// The copy of the weights of a NUMA node: always the shared one.
pub fn replica(_sys_node: usize) -> Option<&'static NNUEParams> {
    None
}

/// Copies of the weights.
pub fn replica_count() -> usize {
    1
}

/// The vector instructions the network runs on.
pub fn simd_label() -> &'static str {
    #[cfg(feature = "embedded")]
    if hook::installed().is_some() {
        return "the host's kernels (P4-B)";
    }
    if cfg!(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "avxvnni"
    )) {
        "AVX2 + AVX-VNNI (P4-B)"
    } else if cfg!(all(target_arch = "x86_64", target_feature = "avx2")) {
        "AVX2 (P4-B)"
    } else {
        "scalar (P4-B)"
    }
}

/// The head of `pos`: its band of material.
pub fn stack(pos: &Position) -> usize {
    let pieces = pos.occupied().count_ones() as usize;
    debug_assert!((2..=32).contains(&pieces), "stack: {pieces} pieces");
    let s = (pieces - 1) / STACK_BAND;
    debug_assert!(s < STACKS);
    s
}

/// The network's output in centipawns: `out × scale / 2^14`, truncated toward zero.
#[inline]
pub fn to_centipawns(out: i32, scale: i32) -> i32 {
    debug_assert!(scale > 0);
    ((out as i64 * scale as i64) / OUTPUT_ONE) as i32
}

// ============================================================
// Accumulators
// ============================================================

/// The move into a ply, read on the board before it is played.
#[derive(Clone, Copy)]
struct AccDelta {
    mv: Move,
    moved_piece: Piece,
    captured_piece: Piece,
}

impl AccDelta {
    /// The delta of a null move.
    const NULL: AccDelta = AccDelta {
        mv: Move::NONE,
        moved_piece: Piece::NONE,
        captured_piece: Piece::NONE,
    };
}

/// One ply of the stack: both perspectives' sums. Under `embedded`, in the order written and
/// 16-byte aligned, so that both perspectives' sums are, for a host's kernels ([`hook`]).
#[derive(Clone)]
#[cfg_attr(feature = "embedded", repr(C, align(16)))]
struct Accumulator {
    values: [[i16; L1_SIZE]; 2],
    accurate: [bool; 2],
    delta: AccDelta,
}

/// At most two rows added and two removed by a move (castling).
struct Changes {
    add: [usize; 2],
    adds: usize,
    sub: [usize; 2],
    subs: usize,
}

impl Changes {
    fn new() -> Changes {
        Changes {
            add: [0; 2],
            adds: 0,
            sub: [0; 2],
            subs: 0,
        }
    }

    fn add(&mut self, f: usize) {
        self.add[self.adds] = f;
        self.adds += 1;
    }

    fn sub(&mut self, f: usize) {
        self.sub[self.subs] = f;
        self.subs += 1;
    }
}

/// The rows `delta` adds and removes for `perspective`, its king on `king_sq`. Only for a
/// move that leaves the perspective's block as it was, so `king_sq` may be that of any ply
/// on the way.
fn changes(delta: &AccDelta, king_sq: Square, perspective: Color) -> Changes {
    let mv = delta.mv;
    let piece = delta.moved_piece;
    let (color, kind) = (piece.color(), piece.piece_type());
    let (from, to) = (mv.from_sq(), mv.to_sq());
    let f = |c: Color, t: PieceType, sq: Square| {
        features::feature_index(c, t, sq, king_sq, perspective)
    };
    let mut ch = Changes::new();
    match mv.move_type() {
        MT_CASTLING => {
            // King takes rook: `to` is the rook's square.
            ch.sub(f(color, PieceType::King, from));
            ch.sub(f(color, PieceType::Rook, to));
            ch.add(f(color, PieceType::King, mv.castle_king_to()));
            ch.add(f(color, PieceType::Rook, mv.castle_rook_to()));
        }
        MT_EN_PASSANT => {
            ch.sub(f(color, PieceType::Pawn, from));
            ch.sub(f(!color, PieceType::Pawn, Square(to.0 ^ 8)));
            ch.add(f(color, PieceType::Pawn, to));
        }
        mt => {
            ch.sub(f(color, kind, from));
            let captured = delta.captured_piece;
            if captured != Piece::NONE {
                ch.sub(f(captured.color(), captured.piece_type(), to));
            }
            let lands = if mt == MT_PROMOTION {
                mv.promo_type()
            } else {
                kind
            };
            ch.add(f(color, lands, to));
        }
    }
    ch
}

/// Whether `delta` changes the block of `perspective`: its king lands in another bucket or
/// on the other half of the board.
fn block_changes(delta: &AccDelta, perspective: Color) -> bool {
    delta.mv != Move::NONE
        && delta.moved_piece.piece_type() == PieceType::King
        && delta.moved_piece.color() == perspective
        && features::needs_refresh(delta.mv.from_sq(), delta.mv.lands_on(), perspective)
}

/// `dst = src + rows added - rows removed`, in one pass.
#[inline]
fn apply(dst: &mut [i16; L1_SIZE], src: &[i16; L1_SIZE], ch: &Changes, params: &NNUEParams) {
    let w = &params.ft_weights;
    match (ch.adds, ch.subs) {
        (1, 1) => kernels::add_sub(dst, src, &w[ch.add[0]], &w[ch.sub[0]]),
        (1, 2) => kernels::add_sub2(dst, src, &w[ch.add[0]], &w[ch.sub[0]], &w[ch.sub[1]]),
        _ => {
            *dst = *src;
            for &f in &ch.add[..ch.adds] {
                kernels::add_row(dst, &w[f]);
            }
            for &f in &ch.sub[..ch.subs] {
                kernels::sub_row(dst, &w[f]);
            }
        }
    }
}

/// A perspective's sums for each of its blocks, with the board they were last brought to
/// ("Finny table"): a refresh only adds and removes the pieces that differ. Under `embedded`,
/// the sums first and 16-byte aligned, as the accumulators' ([`Accumulator`]).
#[derive(Clone)]
#[cfg_attr(feature = "embedded", repr(C, align(16)))]
struct FinnyEntry {
    values: [i16; L1_SIZE],
    pieces: [u64; 12],
}

/// The Finny table of both perspectives: `[perspective][bucket × 2 + mirrored]`.
#[derive(Clone)]
struct FinnyTable {
    entries: Box<[[FinnyEntry; 2 * KING_BUCKET_COUNT]; 2]>,
    /// The weights the sums were made with (their address): other weights empty the table.
    params: usize,
}

impl FinnyTable {
    fn new() -> FinnyTable {
        let empty = FinnyEntry {
            values: [0; L1_SIZE],
            pieces: [0; 12],
        };
        FinnyTable {
            entries: Box::new(std::array::from_fn(|_| {
                std::array::from_fn(|_| empty.clone())
            })),
            params: 0,
        }
    }

    /// Back to the biases and an empty board, for `params`.
    fn reset(&mut self, params: &NNUEParams) {
        for entry in self.entries.iter_mut().flatten() {
            entry.values = params.ft_biases;
            entry.pieces = [0; 12];
        }
        self.params = params as *const NNUEParams as usize;
    }
}

// ============================================================
// Network
// ============================================================

/// How one perspective of the current ply gets up to date.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Plan {
    /// Already accurate.
    Done,
    /// The moves since this accurate ancestor, one pass each.
    Chain(usize),
    /// From the Finny table.
    Full,
}

/// Per-thread network state: the accumulator stack and the Finny table.
#[derive(Clone)]
pub struct Network {
    /// Current ply in the stack.
    index: usize,
    accumulators: Box<[Accumulator]>,
    cache: FinnyTable,
    /// The weights to evaluate with, `None` for the network in service.
    params: Option<&'static NNUEParams>,
}

impl Default for Network {
    fn default() -> Self {
        Network::new()
    }
}

impl Network {
    pub fn new() -> Self {
        let empty = Accumulator {
            values: [[0; L1_SIZE]; 2],
            accurate: [false; 2],
            delta: AccDelta::NULL,
        };
        Network {
            index: 0,
            accumulators: vec![empty; MAX_PLY + 1].into_boxed_slice(),
            cache: FinnyTable::new(),
            params: None,
        }
    }

    /// Evaluate with `params`, or with the network in service when `None`.
    pub fn use_params(&mut self, params: Option<&'static NNUEParams>) {
        self.params = params;
    }

    #[inline]
    fn params(&self) -> &'static NNUEParams {
        match self.params {
            Some(p) => p,
            None => network::params(),
        }
    }

    /// The root accumulators of `pos`. Before every search.
    pub fn refresh(&mut self, pos: &Position) {
        self.index = 0;
        for pov in 0..2 {
            self.refresh_full(pos, pov);
        }
    }

    /// A new ply, after the move `mv` from `pos`. Before `Position::make_move`, so that the
    /// moved and captured pieces are still on the board.
    pub fn push(&mut self, mv: Move, pos: &Position) {
        debug_assert!(mv != Move::NONE);
        self.index += 1;
        debug_assert!(self.index < self.accumulators.len());
        let moved_piece = pos.piece_on(mv.from_sq());
        let captured_piece = match mv.move_type() {
            MT_EN_PASSANT => Piece::new(PieceType::Pawn, !pos.side_to_move),
            MT_CASTLING => Piece::NONE,
            _ => pos.piece_on(mv.to_sq()),
        };
        let acc = &mut self.accumulators[self.index];
        acc.accurate = [false; 2];
        acc.delta = AccDelta {
            mv,
            moved_piece,
            captured_piece,
        };
    }

    /// A new ply after a null move.
    pub fn push_null(&mut self) {
        self.index += 1;
        debug_assert!(self.index < self.accumulators.len());
        let acc = &mut self.accumulators[self.index];
        acc.accurate = [false; 2];
        acc.delta = AccDelta::NULL;
    }

    /// Back one ply, after `Position::unmake_move`.
    #[inline]
    pub fn pop(&mut self) {
        debug_assert!(self.index > 0);
        self.index -= 1;
    }

    /// The evaluation of `pos`, the position of the current ply, in centipawns for the side
    /// to move. Not in check.
    pub fn evaluate(&mut self, pos: &Position) -> i32 {
        debug_assert!(pos.checkers == 0, "NNUE evaluate: called while in check");
        self.ensure_all_updated(pos);
        let params = self.params();
        let acc = &self.accumulators[self.index];
        #[cfg(not(feature = "embedded"))]
        let out = forward(params, &activate(&acc.values, pos.side_to_move), stack(pos));
        #[cfg(feature = "embedded")]
        let out = hook::output(params, &acc.values, pos.side_to_move, stack(pos));
        to_centipawns(out, params.output_scale())
    }

    /// As the main network's `outputs`: the evaluation, and the two doubt outputs, which
    /// this network does not have (0, as for any network trained without them).
    pub fn outputs(&mut self, pos: &Position) -> (i32, [i32; crate::nnue::DOUBT_OUTPUTS]) {
        (self.evaluate(pos), [0; crate::nnue::DOUBT_OUTPUTS])
    }

    /// Both perspectives of the current ply brought up to date, without evaluating: at the
    /// nodes that take their evaluation from the table, so their children update from them.
    pub fn ensure_all_updated(&mut self, pos: &Position) {
        for pov in 0..2 {
            match self.plan(pov) {
                Plan::Done => {}
                Plan::Chain(from) => self.chain(pos, pov, from),
                Plan::Full => self.refresh_full(pos, pov),
            }
        }
    }

    /// Walk back to the nearest accurate ancestor, unless a move on the way changes the
    /// perspective's block.
    fn plan(&self, pov: usize) -> Plan {
        let accs = &self.accumulators;
        if accs[self.index].accurate[pov] {
            return Plan::Done;
        }
        let perspective = if pov == 0 { Color::White } else { Color::Black };
        let mut k = self.index;
        while k > 0 {
            if block_changes(&accs[k].delta, perspective) {
                return Plan::Full;
            }
            k -= 1;
            if accs[k].accurate[pov] {
                return Plan::Chain(k);
            }
        }
        Plan::Full
    }

    /// Every ply after the accurate `from` up to the current one, one move each: their
    /// siblings start from them.
    fn chain(&mut self, pos: &Position, pov: usize, from: usize) {
        let params = self.params();
        let perspective = if pov == 0 { Color::White } else { Color::Black };
        let king_sq = pos.king_sq(perspective);
        for k in from + 1..=self.index {
            let (done, rest) = self.accumulators.split_at_mut(k);
            let (src, dst) = (&done[k - 1], &mut rest[0]);
            if dst.delta.mv == Move::NONE {
                dst.values[pov] = src.values[pov];
            } else {
                let ch = changes(&dst.delta, king_sq, perspective);
                apply(&mut dst.values[pov], &src.values[pov], &ch, params);
            }
            dst.accurate[pov] = true;
        }
    }

    /// The current ply's perspective `pov` from its block's Finny entry, brought to `pos`.
    fn refresh_full(&mut self, pos: &Position, pov: usize) {
        let params = self.params();
        if self.cache.params != params as *const NNUEParams as usize {
            self.cache.reset(params);
        }
        let perspective = if pov == 0 { Color::White } else { Color::Black };
        let king_sq = pos.king_sq(perspective);
        let slot = features::bucket(king_sq, perspective) * 2 + (king_sq.file() >= 4) as usize;
        let entry = &mut self.cache.entries[pov][slot];
        for pc in 0..12u8 {
            let piece = Piece(pc);
            let (old, new) = (entry.pieces[pc as usize], pos.pieces[pc as usize]);
            let feature = |sq| {
                features::feature_index(piece.color(), piece.piece_type(), sq, king_sq, perspective)
            };
            let mut gone = old & !new;
            while gone != 0 {
                let row = &params.ft_weights[feature(bitboard::pop_lsb(&mut gone))];
                kernels::sub_row(&mut entry.values, row);
            }
            let mut came = new & !old;
            while came != 0 {
                let row = &params.ft_weights[feature(bitboard::pop_lsb(&mut came))];
                kernels::add_row(&mut entry.values, row);
            }
            entry.pieces[pc as usize] = new;
        }
        let acc = &mut self.accumulators[self.index];
        acc.values[pov] = entry.values;
        acc.accurate[pov] = true;
    }
}

#[cfg(test)]
mod tests;
