//! 3-file pawn-pawn features for the NNUE aux transformer.
//!
//! 96 pawn identities (48 squares × 2 colours, ranks 2–7) yield
//! `C(96, 2) = 4_560` unordered pairs. A pair is active only when the two
//! pawns sit on the same file or an adjacent file (3-file window).
//!
//! Identities are perspective-relative: the side-to-move's pawns occupy
//! slots 0..48, the opponent's 48..96, after horizontal mirroring and
//! rank-flip so the evaluated king is always on files a–d, rank 1 at the
//! bottom.
//!
//! Feature indices occupy `0 .. PAWN_PAIR_SIZE` of the i8 weight array
//! (threats follow at `THREAT_OFFSET`).

use crate::bitboard::pop_lsb;
use crate::position::Position;
use crate::types::{Piece, Square};

use super::PAWN_PAIR_SIZE;

/// Capacity for the active pawn-pair features of one perspective. Every pair of pawns
/// within one 3-file window is active, so sixteen pawns crowded on three files give
/// C(16, 2) = 120: the bound is the number of pairs of pawns, not what games reach.
pub const MAX_ACTIVE_PAIRS: usize = 128;
const _: () = assert!(MAX_ACTIVE_PAIRS >= 16 * 15 / 2);

/// Capacity for the pairs one move adds or removes. A move removes at most two pawns
/// (the one that moved and one it took) and adds at most one, and a removed pawn pairs
/// with at most the fifteen others: 15 + 14 = 29 pairs lost, 15 gained.
pub const MAX_DELTA_PAIRS: usize = 64;
const _: () = assert!(MAX_DELTA_PAIRS >= 15 + 14);

const FILE_A: u64 = 0x0101_0101_0101_0101;

/// `PP_MASK[sq]`: files of `sq` and its neighbours, empty on ranks 1 and 8.
#[rustfmt::skip]
pub const PP_MASK: [u64; 64] = {
    let mut table = [0u64; 64];
    let mut sq = 8;
    while sq < 56 {
        let file = sq & 7;
        let mut m = FILE_A << file;
        if file > 0 {
            m |= FILE_A << (file - 1);
        }
        if file < 7 {
            m |= FILE_A << (file + 1);
        }
        table[sq] = m;
        sq += 1;
    }
    table
};

/// Unordered pair index `C(hi, 2) + lo` in `0 .. PAWN_PAIR_SIZE`.
#[inline]
pub fn pair_index(id_a: usize, id_b: usize) -> usize {
    debug_assert!(id_a < 96, "pawn id {id_a} out of 0..96");
    debug_assert!(id_b < 96, "pawn id {id_b} out of 0..96");
    debug_assert_ne!(id_a, id_b);
    let lo = id_a.min(id_b);
    let hi = id_a.max(id_b);
    let idx = hi * (hi - 1) / 2 + lo;
    debug_assert!(idx < PAWN_PAIR_SIZE, "pair index {idx} >= {PAWN_PAIR_SIZE}");
    idx
}

/// Pawn identity in `0..48` (friendly) or `48..96` (enemy) after orientation.
#[inline]
fn pawn_id(sq: Square, enemy_offset: usize, square_flip: usize) -> usize {
    let oriented = (sq.0 as usize) ^ square_flip;
    debug_assert!(
        oriented >= 8 && oriented < 56,
        "oriented pawn square {oriented} not on ranks 2–7"
    );
    enemy_offset + (oriented - 8)
}

/// Collect active pawn-pair feature indices for one perspective.
pub fn collect_for_pov(
    white_pawns: u64,
    black_pawns: u64,
    pov: usize,
    mirrored: bool,
    out: &mut [u32; MAX_ACTIVE_PAIRS],
) -> usize {
    debug_assert!(pov < 2);
    let square_flip = (7 * mirrored as usize) ^ (56 * pov);
    let (friendly, enemy) = if pov == 0 {
        (white_pawns, black_pawns)
    } else {
        (black_pawns, white_pawns)
    };

    let mut n = 0usize;
    emit_pairs(friendly, friendly, 0, 0, square_flip, true, out, &mut n);
    emit_pairs(friendly, enemy, 0, 48, square_flip, false, out, &mut n);
    emit_pairs(enemy, enemy, 48, 48, square_flip, true, out, &mut n);
    n
}

/// Collect pairs from `outer` × (`inner` ∩ window). When `same` is true the
/// inner loop walks the remaining bits of `outer` so each unordered pair is
/// emitted once.
#[allow(clippy::too_many_arguments)]
fn emit_pairs(
    mut outer: u64,
    inner_bb: u64,
    outer_off: usize,
    inner_off: usize,
    square_flip: usize,
    same: bool,
    out: &mut [u32; MAX_ACTIVE_PAIRS],
    n: &mut usize,
) {
    while outer != 0 {
        let sq = pop_lsb(&mut outer);
        let id = pawn_id(sq, outer_off, square_flip);
        let mut inner = if same {
            outer & inner_bb & PP_MASK[sq.index()]
        } else {
            inner_bb & PP_MASK[sq.index()]
        };
        while inner != 0 {
            let t = pop_lsb(&mut inner);
            let other = pawn_id(t, inner_off, square_flip);
            debug_assert!(*n < MAX_ACTIVE_PAIRS, "too many pawn-pair features");
            out[*n] = pair_index(id, other) as u32;
            *n += 1;
        }
    }
}

/// Pairs lost and gained between two pawn configurations, for one perspective.
///
/// A pawn move changes a handful of pairs — those of the pawn that left, of the pawn
/// that arrived, of a pawn captured — while every pair among the untouched pawns stays
/// exactly as it was. Re-enumerating both whole sets would subtract and re-add all of
/// those (some forty 1 KB weight rows per perspective, for a net change of nothing), so
/// only the pairs touching a changed pawn are emitted: `subs` are the pairs of the old
/// set that involve a removed pawn, `adds` the pairs of the new set that involve an
/// added pawn. Each pair is emitted once, even when both of its pawns changed.
///
/// The two configurations need not be one move apart: `N` = [`MAX_DELTA_PAIRS`] holds
/// what a move changes, [`MAX_ACTIVE_PAIRS`] any difference at all, since `subs` are
/// pairs of the old set and `adds` pairs of the new one.
///
/// Returns `(n_subs, n_adds)`.
#[allow(clippy::too_many_arguments)]
pub fn collect_delta_for_pov<const N: usize>(
    old_white: u64,
    old_black: u64,
    new_white: u64,
    new_black: u64,
    pov: usize,
    mirrored: bool,
    subs: &mut [u32; N],
    adds: &mut [u32; N],
) -> (usize, usize) {
    debug_assert!(pov < 2);
    let square_flip = (7 * mirrored as usize) ^ (56 * pov);
    let (old_f, old_e, new_f, new_e) = if pov == 0 {
        (old_white, old_black, new_white, new_black)
    } else {
        (old_black, old_white, new_black, new_white)
    };
    let n_subs = emit_touching(
        old_f & !new_f,
        old_e & !new_e,
        old_f,
        old_e,
        square_flip,
        subs,
    );
    let n_adds = emit_touching(
        new_f & !old_f,
        new_e & !old_e,
        new_f,
        new_e,
        square_flip,
        adds,
    );
    (n_subs, n_adds)
}

/// Pairs of the set (`set_f`, `set_e`) that involve at least one pawn of
/// (`changed_f`, `changed_e`). A changed pawn leaves the partner sets once handled, so
/// a pair of two changed pawns is produced exactly once and no pawn pairs with itself.
fn emit_touching<const N: usize>(
    mut changed_f: u64,
    mut changed_e: u64,
    mut set_f: u64,
    mut set_e: u64,
    square_flip: usize,
    out: &mut [u32; N],
) -> usize {
    debug_assert!(
        changed_f & !set_f == 0 && changed_e & !set_e == 0,
        "a changed pawn must belong to the set its pairs are taken from"
    );
    let mut n = 0usize;
    while changed_f != 0 {
        let sq = pop_lsb(&mut changed_f);
        set_f &= !(1u64 << sq.0);
        let id = pawn_id(sq, 0, square_flip);
        let window = PP_MASK[sq.index()];
        emit_partners(id, set_f & window, 0, square_flip, out, &mut n);
        emit_partners(id, set_e & window, 48, square_flip, out, &mut n);
    }
    while changed_e != 0 {
        let sq = pop_lsb(&mut changed_e);
        set_e &= !(1u64 << sq.0);
        let id = pawn_id(sq, 48, square_flip);
        let window = PP_MASK[sq.index()];
        emit_partners(id, set_f & window, 0, square_flip, out, &mut n);
        emit_partners(id, set_e & window, 48, square_flip, out, &mut n);
    }
    n
}

/// Pairs between pawn `id` and every pawn of `partners`.
#[inline]
fn emit_partners<const N: usize>(
    id: usize,
    mut partners: u64,
    partner_off: usize,
    square_flip: usize,
    out: &mut [u32; N],
    n: &mut usize,
) {
    while partners != 0 {
        let t = pop_lsb(&mut partners);
        let other = pawn_id(t, partner_off, square_flip);
        debug_assert!(*n < N, "too many pawn-pair changes for a buffer of {N}");
        out[*n] = pair_index(id, other) as u32;
        *n += 1;
    }
}

/// [`collect_delta_for_pov`] for both perspectives in one walk.
///
/// The pawns that changed and their partners are the same squares seen from either
/// side: only the identities differ, by the orientation of each side's king and by
/// which colour is the perspective's own. The walk over the changed pawns and their
/// windows is done once, and each pair is indexed twice.
///
/// `old` and `new` are `[white, black]`. `subs[pov]` and `adds[pov]` receive the same
/// number of pairs for both perspectives: `(n_subs, n_adds)`. Their order differs from
/// [`collect_delta_for_pov`]'s (white pawns first here, the perspective's own first
/// there), which the accumulator cannot tell: its sums are wrapping.
pub fn collect_delta_both<const N: usize>(
    old: [u64; 2],
    new: [u64; 2],
    mirrored: [bool; 2],
    subs: &mut [[u32; N]; 2],
    adds: &mut [[u32; N]; 2],
) -> (usize, usize) {
    let flips = [7 * mirrored[0] as usize, (7 * mirrored[1] as usize) ^ 56];
    let n_subs = emit_touching_both([old[0] & !new[0], old[1] & !new[1]], old, flips, subs);
    let n_adds = emit_touching_both([new[0] & !old[0], new[1] & !old[1]], new, flips, adds);
    (n_subs, n_adds)
}

/// [`emit_touching`] for both perspectives: `changed` and `set` are `[white, black]`,
/// `flips` the square orientation of each perspective.
fn emit_touching_both<const N: usize>(
    mut changed: [u64; 2],
    mut set: [u64; 2],
    flips: [usize; 2],
    out: &mut [[u32; N]; 2],
) -> usize {
    debug_assert!(
        changed[0] & !set[0] == 0 && changed[1] & !set[1] == 0,
        "a changed pawn must belong to the set its pairs are taken from"
    );
    // The identity of the pawn of `color` on `sq` for `pov`: its own pawns in 0..48,
    // the other side's in 48..96.
    let id = |sq: Square, color: usize, pov: usize| pawn_id(sq, 48 * (color ^ pov), flips[pov]);
    let mut n = 0usize;
    for color in 0..2 {
        while changed[color] != 0 {
            let sq = pop_lsb(&mut changed[color]);
            set[color] &= !(1u64 << sq.0);
            let ids = [id(sq, color, 0), id(sq, color, 1)];
            let window = PP_MASK[sq.index()];
            for partner_color in 0..2 {
                let mut partners = set[partner_color] & window;
                while partners != 0 {
                    let t = pop_lsb(&mut partners);
                    debug_assert!(n < N, "too many pawn-pair changes for a buffer of {N}");
                    out[0][n] = pair_index(ids[0], id(t, partner_color, 0)) as u32;
                    out[1][n] = pair_index(ids[1], id(t, partner_color, 1)) as u32;
                    n += 1;
                }
            }
        }
    }
    n
}

/// Dump sorted pawn-pair indices for both perspectives (STM first).
pub fn dump_features(pos: &Position) {
    let stm = pos.side_to_move;
    let wp = pos.pieces[Piece::WHITE_PAWN.index()];
    let bp = pos.pieces[Piece::BLACK_PAWN.index()];
    for (label, color) in [("stm", stm), ("ntm", !stm)] {
        let pov = color.index();
        let mirrored = pos.king_sq(color).file() >= 4;
        let mut feats = [0u32; MAX_ACTIVE_PAIRS];
        let n = collect_for_pov(wp, bp, pov, mirrored, &mut feats);
        let mut v: Vec<u32> = feats[..n].to_vec();
        v.sort_unstable();
        let strs: Vec<String> = v.iter().map(|f| f.to_string()).collect();
        println!("pp-{label}:{}", strs.join(","));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::position::Position;

    const START: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    #[test]
    fn pair_index_covers_the_triangle() {
        assert_eq!(pair_index(0, 1), 0);
        assert_eq!(pair_index(1, 0), 0);
        assert_eq!(pair_index(0, 2), 1);
        assert_eq!(pair_index(1, 2), 2);
        assert_eq!(pair_index(94, 95), 95 * 94 / 2 + 94);
        assert_eq!(pair_index(94, 95), PAWN_PAIR_SIZE - 1);
    }

    #[test]
    fn startpos_pairs_are_in_range() {
        let pos = Position::from_fen(START).unwrap();
        let wp = pos.pieces[Piece::WHITE_PAWN.index()];
        let bp = pos.pieces[Piece::BLACK_PAWN.index()];
        let mut feats = [0u32; MAX_ACTIVE_PAIRS];
        let n = collect_for_pov(wp, bp, 0, false, &mut feats);
        assert!(n > 0, "startpos must have pawn pairs");
        assert!(n <= MAX_ACTIVE_PAIRS);
        for i in 0..n {
            assert!((feats[i] as usize) < PAWN_PAIR_SIZE);
        }
    }

    #[test]
    fn empty_board_has_no_pairs() {
        let mut feats = [0u32; MAX_ACTIVE_PAIRS];
        let n = collect_for_pov(0, 0, 0, false, &mut feats);
        assert_eq!(n, 0);
    }

    /// The delta of a move must be exactly what the full enumerations lose and gain:
    /// every legal move of every bench position, both perspectives, both mirrorings.
    #[test]
    fn the_delta_is_the_symmetric_difference_of_the_full_enumerations() {
        use crate::bench::POSITIONS;
        use crate::movegen;
        use crate::types::{ArrayBuf, Move};
        use std::collections::BTreeSet;

        let full = |wp: u64, bp: u64, pov: usize, mirrored: bool| -> BTreeSet<u32> {
            let mut feats = [0u32; MAX_ACTIVE_PAIRS];
            let n = collect_for_pov(wp, bp, pov, mirrored, &mut feats);
            let set: BTreeSet<u32> = feats[..n].iter().copied().collect();
            assert_eq!(set.len(), n, "full enumeration emitted a pair twice");
            set
        };

        let mut checked = 0usize;
        for fen in POSITIONS.iter() {
            let mut pos = Position::from_fen(fen).unwrap();
            let old_wp = pos.pieces[Piece::WHITE_PAWN.index()];
            let old_bp = pos.pieces[Piece::BLACK_PAWN.index()];
            let mut buf = ArrayBuf::<Move, 256>::new();
            let n_moves = movegen::generate_legal_moves(&pos, &mut buf);
            for i in 0..n_moves {
                let mv = buf[i];
                pos.make_move(mv);
                let new_wp = pos.pieces[Piece::WHITE_PAWN.index()];
                let new_bp = pos.pieces[Piece::BLACK_PAWN.index()];
                for pov in 0..2 {
                    for mirrored in [false, true] {
                        let before = full(old_wp, old_bp, pov, mirrored);
                        let after = full(new_wp, new_bp, pov, mirrored);
                        let mut subs = [0u32; MAX_DELTA_PAIRS];
                        let mut adds = [0u32; MAX_DELTA_PAIRS];
                        let (ns, na) = collect_delta_for_pov(
                            old_wp, old_bp, new_wp, new_bp, pov, mirrored, &mut subs, &mut adds,
                        );
                        let subs: Vec<u32> = subs[..ns].to_vec();
                        let adds: Vec<u32> = adds[..na].to_vec();
                        let sub_set: BTreeSet<u32> = subs.iter().copied().collect();
                        let add_set: BTreeSet<u32> = adds.iter().copied().collect();
                        assert_eq!(sub_set.len(), ns, "{fen} {mv:?}: a sub emitted twice");
                        assert_eq!(add_set.len(), na, "{fen} {mv:?}: an add emitted twice");
                        let lost: BTreeSet<u32> = before.difference(&after).copied().collect();
                        let gained: BTreeSet<u32> = after.difference(&before).copied().collect();
                        assert_eq!(sub_set, lost, "{fen} {mv:?} pov {pov} mirrored {mirrored}");
                        assert_eq!(
                            add_set, gained,
                            "{fen} {mv:?} pov {pov} mirrored {mirrored}"
                        );
                        checked += 1;
                    }
                }
                pos.unmake_move(mv);
            }
        }
        assert!(checked > 1000, "only {checked} cases checked");
    }

    /// The walk shared by both perspectives must emit, for each of them, the pairs its
    /// own walk emits: every legal move of every bench position, the four mirrorings.
    #[test]
    fn the_shared_delta_emits_what_each_perspective_emits_alone() {
        use crate::bench::POSITIONS;
        use crate::movegen;
        use crate::types::{ArrayBuf, Move};

        let mut checked = 0usize;
        for fen in POSITIONS.iter() {
            let mut pos = Position::from_fen(fen).unwrap();
            let old = [pos.pieces[Piece::WHITE_PAWN.index()], pos.pieces[Piece::BLACK_PAWN.index()]];
            let mut buf = ArrayBuf::<Move, 256>::new();
            let n_moves = movegen::generate_legal_moves(&pos, &mut buf);
            for i in 0..n_moves {
                let mv = buf[i];
                pos.make_move(mv);
                let new =
                    [pos.pieces[Piece::WHITE_PAWN.index()], pos.pieces[Piece::BLACK_PAWN.index()]];
                for mirrored in [[false, false], [false, true], [true, false], [true, true]] {
                    let mut subs = [[0u32; MAX_DELTA_PAIRS]; 2];
                    let mut adds = [[0u32; MAX_DELTA_PAIRS]; 2];
                    let (ns, na) = collect_delta_both(old, new, mirrored, &mut subs, &mut adds);
                    for pov in 0..2 {
                        let mut want_subs = [0u32; MAX_DELTA_PAIRS];
                        let mut want_adds = [0u32; MAX_DELTA_PAIRS];
                        let (ws, wa) = collect_delta_for_pov(
                            old[0], old[1], new[0], new[1], pov, mirrored[pov],
                            &mut want_subs, &mut want_adds,
                        );
                        let sorted = |v: &[u32]| {
                            let mut v = v.to_vec();
                            v.sort_unstable();
                            v
                        };
                        assert_eq!((ns, na), (ws, wa), "{fen} {mv:?} pov {pov}: counts");
                        assert_eq!(
                            sorted(&subs[pov][..ns]),
                            sorted(&want_subs[..ws]),
                            "{fen} {mv:?} pov {pov} {mirrored:?}: subs"
                        );
                        assert_eq!(
                            sorted(&adds[pov][..na]),
                            sorted(&want_adds[..wa]),
                            "{fen} {mv:?} pov {pov} {mirrored:?}: adds"
                        );
                        checked += 1;
                    }
                }
                pos.unmake_move(mv);
            }
        }
        assert!(checked > 1000, "only {checked} cases checked");
    }

    /// Reachable structures with more active pairs than the old capacity of 64: the full
    /// enumeration aborted the engine on them. Both counts, and the delta of every legal
    /// move against the full enumerations.
    #[test]
    fn crowded_pawn_structures_fit_the_capacity() {
        use crate::movegen;
        use crate::types::{ArrayBuf, Move};
        use std::collections::BTreeSet;

        for (fen, expected) in [
            ("k7/3pp2p/3pp2P/2PpP3/2PpP1p1/3PP3/3P4/K7 w - - 0 1", 71),
            ("4k3/2pp3p/2pp3p/2pp4/2PP4/2PP3P/2PP3P/4K3 w - - 0 1", 72),
        ] {
            let mut pos = Position::from_fen(fen).unwrap();
            let full = |pos: &Position, pov: usize, mirrored: bool| -> BTreeSet<u32> {
                let mut feats = [0u32; MAX_ACTIVE_PAIRS];
                let n = collect_for_pov(
                    pos.pieces[Piece::WHITE_PAWN.index()],
                    pos.pieces[Piece::BLACK_PAWN.index()],
                    pov,
                    mirrored,
                    &mut feats,
                );
                assert_eq!(n, expected, "{fen} pov {pov} mirrored {mirrored}");
                feats[..n].iter().copied().collect()
            };
            for pov in 0..2 {
                for mirrored in [false, true] {
                    assert_eq!(full(&pos, pov, mirrored).len(), expected);
                }
            }

            let old_wp = pos.pieces[Piece::WHITE_PAWN.index()];
            let old_bp = pos.pieces[Piece::BLACK_PAWN.index()];
            let mut buf = ArrayBuf::<Move, 256>::new();
            let n_moves = movegen::generate_legal_moves(&pos, &mut buf);
            for i in 0..n_moves {
                let mv = buf[i];
                pos.make_move(mv);
                let new_wp = pos.pieces[Piece::WHITE_PAWN.index()];
                let new_bp = pos.pieces[Piece::BLACK_PAWN.index()];
                for pov in 0..2 {
                    for mirrored in [false, true] {
                        let after = {
                            let mut feats = [0u32; MAX_ACTIVE_PAIRS];
                            let n = collect_for_pov(new_wp, new_bp, pov, mirrored, &mut feats);
                            feats[..n].iter().copied().collect::<BTreeSet<u32>>()
                        };
                        let before = {
                            let mut feats = [0u32; MAX_ACTIVE_PAIRS];
                            let n = collect_for_pov(old_wp, old_bp, pov, mirrored, &mut feats);
                            feats[..n].iter().copied().collect::<BTreeSet<u32>>()
                        };
                        let mut subs = [0u32; MAX_DELTA_PAIRS];
                        let mut adds = [0u32; MAX_DELTA_PAIRS];
                        let (ns, na) = collect_delta_for_pov(
                            old_wp, old_bp, new_wp, new_bp, pov, mirrored, &mut subs, &mut adds,
                        );
                        let mut inc = before.clone();
                        for f in &subs[..ns] {
                            assert!(inc.remove(f), "{fen} {mv:?}: sub of an inactive pair");
                        }
                        for &f in &adds[..na] {
                            assert!(inc.insert(f), "{fen} {mv:?}: add of an active pair");
                        }
                        assert_eq!(inc, after, "{fen} {mv:?} pov {pov} mirrored {mirrored}");
                    }
                }
                pos.unmake_move(mv);
            }
        }
    }

    #[test]
    fn adjacent_pawns_on_rank_2_form_a_pair() {
        let a2 = 1u64 << Square::A2.0;
        let b2 = 1u64 << Square::B2.0;
        let mut feats = [0u32; MAX_ACTIVE_PAIRS];
        let n = collect_for_pov(a2 | b2, 0, 0, false, &mut feats);
        assert_eq!(n, 1);
        // a2 → id 0, b2 → id 1, pair 0.
        assert_eq!(feats[0], 0);
    }
}
