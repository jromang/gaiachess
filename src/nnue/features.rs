//! K32H3 piece-square feature indexing: own king square (32 buckets after mirroring)
//! times the heavy material the perspective faces (3 states).
//!
//! Each feature is uniquely identified by:
//! `block(king, state) × 704 + plane × 64 + relative_sq`
//!
//! When the perspective king is on files e-h, all squares are horizontally
//! mirrored (XOR file with 7) so the network only learns one half: the 32
//! squares of files a-d are the 32 king buckets. A block is a state and a king
//! bucket, `state × 32 + bucket`: the blocks of a state are contiguous.
//!
//! States, in order of increasing heavy material: no rook or queen on the board;
//! some, but the opponent of the perspective has no queen; the opponent has a queen.
//!
//! Planes: the perspective's pawn to queen (0..5), the opponent's pawn to queen
//! (5..10), and one plane shared by both kings (10). The perspective's king can
//! only stand on the bucket's own square, where the opponent's king never stands:
//! one plane holds both without a collision.

use crate::types::{Color, PieceType, Square};

use super::{KING_BUCKET_COUNT, PSQ_PER_BLOCK, PSQ_PER_STATE, PSQ_STATES};

/// Plane shared by both kings.
pub const KING_PLANE: usize = 10;

/// Maps king square (after perspective flip) to its king bucket (0..32).
///
/// Every square of files a-d is its own bucket; files e-h repeat them mirrored,
/// which a mirrored perspective never reads (its king is brought to a-d first).
#[rustfmt::skip]
pub const KING_BUCKETS: [usize; 64] = [
     0,  1,  2,  3,  3,  2,  1,  0,  // rank 1
     4,  5,  6,  7,  7,  6,  5,  4,  // rank 2
     8,  9, 10, 11, 11, 10,  9,  8,  // rank 3
    12, 13, 14, 15, 15, 14, 13, 12,  // rank 4
    16, 17, 18, 19, 19, 18, 17, 16,  // rank 5
    20, 21, 22, 23, 23, 22, 21, 20,  // rank 6
    24, 25, 26, 27, 27, 26, 25, 24,  // rank 7
    28, 29, 30, 31, 31, 30, 29, 28,  // rank 8
];

/// Compute the flip mask for a given perspective king square and perspective color.
///
/// - File mirror: XOR with 7 when king is on files e-h (file >= 4).
/// - Rank flip: XOR with 56 for Black perspective (so both see from their own side).
#[inline(always)]
pub fn flip_mask(king_sq: Square, perspective: Color) -> u8 {
    (7 * (king_sq.file() >= 4) as u8) ^ (56 * perspective as u8)
}

/// The heavy-material state of `perspective` in `pieces` (bitboards by raw piece):
/// 2 when its opponent has a queen, else 1 when a rook or a queen of either side is
/// left on the board, else 0.
#[inline(always)]
pub fn state(pieces: &[u64; 12], perspective: Color) -> usize {
    use crate::types::Piece;
    let bb = |pt: PieceType, c: Color| pieces[Piece::new(pt, c).index()];
    if bb(PieceType::Queen, !perspective) != 0 {
        2
    } else {
        let heavy = bb(PieceType::Queen, perspective)
            | bb(PieceType::Rook, perspective)
            | bb(PieceType::Rook, !perspective);
        (heavy != 0) as usize
    }
}

/// The state a perspective is in with `opponent_queens` queens against it and
/// `heavy` rooks and queens on the board, both sides counted.
#[inline(always)]
pub fn state_of_counts(opponent_queens: u32, heavy: u32) -> usize {
    debug_assert!(opponent_queens <= heavy);
    if opponent_queens != 0 { 2 } else { (heavy != 0) as usize }
}

/// The block of `perspective` for its king on `king_sq` in `state`:
/// `state × 32 + bucket`.
#[inline(always)]
pub fn block(king_sq: Square, perspective: Color, state: usize) -> usize {
    debug_assert!(state < PSQ_STATES, "K32H3 state {state}");
    let flip = flip_mask(king_sq, perspective);
    let bucket = KING_BUCKETS[(king_sq.0 ^ flip) as usize];
    debug_assert!(bucket < KING_BUCKET_COUNT);
    state * KING_BUCKET_COUNT + bucket
}

/// The plane of a piece of `piece_type`, from the side of `is_enemy`.
#[inline(always)]
pub fn plane(piece_type: PieceType, is_enemy: bool) -> usize {
    if piece_type == PieceType::King {
        KING_PLANE
    } else {
        debug_assert!(piece_type.index() < 5);
        is_enemy as usize * 5 + piece_type.index()
    }
}

/// Compute the feature index for a piece on a square, from a given perspective.
///
/// Returns an index in `0..PSQ_SIZE`.
#[inline(always)]
pub fn feature_index(
    piece_color: Color,
    piece_type: PieceType,
    square: Square,
    king_sq: Square,
    perspective: Color,
    state: usize,
) -> usize {
    debug_assert!(state < PSQ_STATES, "K32H3 state {state}");
    let flip = flip_mask(king_sq, perspective);
    let rel_sq = (square.0 ^ flip) as usize;
    let piece = piece_type.index() * 2 + piece_color.index();
    let idx = state * PSQ_PER_STATE
        + PSQ_OFFSETS[perspective.index()][king_sq.index()][piece] as usize
        + rel_sq;
    debug_assert_eq!(
        idx,
        block(king_sq, perspective, state) * PSQ_PER_BLOCK
            + plane(piece_type, piece_color != perspective) * 64
            + rel_sq,
        "K32H3 offset table"
    );
    debug_assert!(idx < super::PSQ_SIZE, "K32H3 index {idx}");
    idx
}

/// `bucket × PSQ_PER_BLOCK + plane × 64` by perspective, king square and piece
/// (`type × 2 + colour`): everything of a feature index within its state but the
/// square, which a move asks for two or three pieces under the same king.
static PSQ_OFFSETS: [[[u16; 12]; 64]; 2] = build_psq_offsets();

const fn build_psq_offsets() -> [[[u16; 12]; 64]; 2] {
    let mut out = [[[0u16; 12]; 64]; 2];
    let mut perspective = 0;
    while perspective < 2 {
        let mut king = 0;
        while king < 64 {
            let flip = (if (king & 7) >= 4 { 7 } else { 0 }) ^ (56 * perspective);
            let bucket = KING_BUCKETS[king ^ flip];
            let mut piece = 0;
            while piece < 12 {
                let (pt, color) = (piece / 2, piece % 2);
                let plane = if pt == 5 {
                    KING_PLANE
                } else {
                    (color != perspective) as usize * 5 + pt
                };
                let offset = bucket * PSQ_PER_BLOCK + plane * 64;
                assert!(offset + 63 < PSQ_PER_STATE && PSQ_PER_STATE <= u16::MAX as usize);
                out[perspective][king][piece] = offset as u16;
                piece += 1;
            }
            king += 1;
        }
        perspective += 1;
    }
    out
}

/// Check whether an accumulator refresh is needed when the king moves.
///
/// Refresh is needed when the king changes bucket or crosses the vertical midline
/// (which changes the file-mirroring, affecting ALL feature indices). With one
/// bucket per square of a half, that is any king move that changes its square.
#[inline(always)]
pub fn needs_refresh(king_from: Square, king_to: Square, perspective: Color) -> bool {
    let flip_from = (king_from.0 ^ (56 * perspective as u8)) as usize;
    let flip_to = (king_to.0 ^ (56 * perspective as u8)) as usize;
    KING_BUCKETS[flip_from] != KING_BUCKETS[flip_to]
        || (king_from.file() >= 4) != (king_to.file() >= 4)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Color, PieceType, Square};

    #[test]
    fn test_feature_index_symmetric() {
        // A white pawn on e2, from White's perspective with king on e1
        let idx1 = feature_index(Color::White, PieceType::Pawn, Square::E2, Square::E1, Color::White, 2);
        // Same pawn, king on d1 (no mirror) — should give different bucket
        let idx2 = feature_index(Color::White, PieceType::Pawn, Square::E2, Square::D1, Color::White, 2);
        assert_ne!(idx1, idx2);
    }

    #[test]
    fn test_feature_index_mirror() {
        // King on e1 (file 4 >= 4, so mirror): pawn on e2 should map same as pawn on d2 with king on d1
        let idx_mirrored = feature_index(Color::White, PieceType::Pawn, Square::E2, Square::E1, Color::White, 0);
        let idx_natural = feature_index(Color::White, PieceType::Pawn, Square::D2, Square::D1, Color::White, 0);
        assert_eq!(idx_mirrored, idx_natural);
    }

    #[test]
    fn a_state_selects_its_own_run_of_blocks() {
        let rook = |state| feature_index(Color::Black, PieceType::Rook, Square::A8, Square::G1, Color::White, state);
        assert_eq!(rook(1), rook(0) + PSQ_PER_STATE);
        assert_eq!(rook(2), rook(1) + PSQ_PER_STATE);
        assert!(rook(0) < PSQ_PER_STATE);
    }

    #[test]
    fn the_state_follows_the_heavy_material() {
        use crate::position::Position;
        let cases = [
            // No rook, no queen.
            ("4k3/pppp4/8/8/8/8/PPPP4/4K3 w - - 0 1", [0, 0]),
            ("4k1n1/8/8/8/8/8/8/2B1K3 w - - 0 1", [0, 0]),
            // A rook is enough for both sides to leave state 0.
            ("4k3/8/8/8/8/8/8/R3K3 w - - 0 1", [1, 1]),
            // White's queen: Black faces it, White faces none but a heavy piece is left.
            ("4k3/8/8/8/8/8/8/3QK3 w - - 0 1", [1, 2]),
            ("3qk3/8/8/8/8/8/8/R3K3 w - - 0 1", [2, 1]),
            ("3qk3/8/8/8/8/8/8/3QK3 w - - 0 1", [2, 2]),
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", [2, 2]),
        ];
        for (fen, want) in cases {
            let pos = Position::from_fen(fen).unwrap();
            let got = [state(&pos.pieces, Color::White), state(&pos.pieces, Color::Black)];
            assert_eq!(got, want, "{fen}");
        }
        assert_eq!(state_of_counts(0, 0), 0);
        assert_eq!(state_of_counts(0, 3), 1);
        assert_eq!(state_of_counts(1, 1), 2);
    }

    #[test]
    fn both_kings_share_a_plane_without_colliding() {
        for king in 0..64u8 {
            for &persp in &[Color::White, Color::Black] {
                let own = feature_index(persp, PieceType::King, Square(king), Square(king), persp, 0);
                for other in (0..64u8).filter(|&s| s != king) {
                    let theirs =
                        feature_index(!persp, PieceType::King, Square(other), Square(king), persp, 0);
                    assert_ne!(own, theirs, "king {king}, other {other}");
                }
            }
        }
    }

    #[test]
    fn every_square_of_a_half_is_its_own_bucket() {
        assert!(needs_refresh(Square::A1, Square::B1, Color::White));
        assert!(needs_refresh(Square::A5, Square::B6, Color::White));
        assert!(!needs_refresh(Square::E1, Square::E1, Color::White));
        assert!(needs_refresh(Square::D1, Square::E1, Color::White));
    }

    #[test]
    fn test_feature_index_bounds() {
        use super::super::PSQ_SIZE;
        let types = [
            PieceType::Pawn,
            PieceType::Knight,
            PieceType::Bishop,
            PieceType::Rook,
            PieceType::Queen,
            PieceType::King,
        ];
        for king in 0..64u8 {
            for sq in 0..64u8 {
                for &pt in &types {
                    for &color in &[Color::White, Color::Black] {
                        for &persp in &[Color::White, Color::Black] {
                            for state in 0..PSQ_STATES {
                                let idx = feature_index(color, pt, Square(sq), Square(king), persp, state);
                                assert!(idx < PSQ_SIZE, "idx={idx} >= PSQ_SIZE={PSQ_SIZE}");
                            }
                        }
                    }
                }
            }
        }
    }
}
