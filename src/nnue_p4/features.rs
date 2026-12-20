//! K16 piece-square feature indexing of the P4-B network: own king square, 16 buckets after
//! mirroring, no queen state.
//!
//! Each feature is `bucket × 768 + plane × 64 + relative_sq`, with the twelve planes of
//! Chess768 (gaianet8's): the perspective's pawn to king (0..6), then the opponent's (6..12).
//! When the perspective's king is on files e-h, every square is mirrored (XOR file with 7);
//! for Black, every rank is flipped (XOR 56).
//!
//! Not T7's eleven planes: T7 merges the two kings into one plane, which holds only because
//! each of its buckets is a single square, where the own king always stands. Here ranks 5-8
//! fold onto rank 4: in bucket 12 a king on a5 may be the perspective's (its king on a5) or
//! the opponent's (its king on a4), and one weight cannot be both.

use crate::types::{Color, PieceType, Square};

use super::PSQ_PER_BLOCK;

/// King square (after the perspective's flip) to its bucket (0..16): gaianet8's layout of
/// April 2026, one bucket per square of files a-d on ranks 1-4, ranks 5-8 folded onto rank 4.
/// Files e-h repeat files a-d mirrored, which a mirrored perspective never reads.
#[rustfmt::skip]
pub const KING_BUCKETS: [usize; 64] = [
     0,  1,  2,  3,  3,  2,  1,  0,  // rank 1
     4,  5,  6,  7,  7,  6,  5,  4,  // rank 2
     8,  9, 10, 11, 11, 10,  9,  8,  // rank 3
    12, 13, 14, 15, 15, 14, 13, 12,  // rank 4
    12, 13, 14, 15, 15, 14, 13, 12,  // rank 5 (= rank 4)
    12, 13, 14, 15, 15, 14, 13, 12,  // rank 6 (= rank 4)
    12, 13, 14, 15, 15, 14, 13, 12,  // rank 7 (= rank 4)
    12, 13, 14, 15, 15, 14, 13, 12,  // rank 8 (= rank 4)
];

/// The perspective's flip: files mirrored when its king is on files e-h, ranks flipped for
/// Black.
#[inline(always)]
pub fn flip_mask(king_sq: Square, perspective: Color) -> u8 {
    (7 * (king_sq.file() >= 4) as u8) ^ (56 * perspective as u8)
}

/// The bucket of `perspective` with its king on `king_sq`.
#[inline(always)]
pub fn bucket(king_sq: Square, perspective: Color) -> usize {
    let b = KING_BUCKETS[(king_sq.0 ^ flip_mask(king_sq, perspective)) as usize];
    debug_assert!(b < super::KING_BUCKET_COUNT);
    b
}

/// The plane of a piece of `piece_type`, from the side of `is_enemy`.
#[inline(always)]
pub fn plane(piece_type: PieceType, is_enemy: bool) -> usize {
    is_enemy as usize * 6 + piece_type.index()
}

/// The feature of a piece on `square`, seen from `perspective` with its king on `king_sq`.
#[inline(always)]
pub fn feature_index(
    piece_color: Color,
    piece_type: PieceType,
    square: Square,
    king_sq: Square,
    perspective: Color,
) -> usize {
    let flip = flip_mask(king_sq, perspective);
    let idx = bucket(king_sq, perspective) * PSQ_PER_BLOCK
        + plane(piece_type, piece_color != perspective) * 64
        + (square.0 ^ flip) as usize;
    debug_assert!(idx < super::PSQ_SIZE, "K16 index {idx}");
    idx
}

/// Whether a king move from `from` to `to` changes the block of its own perspective: another
/// bucket, or the other half of the board (every square's mirroring changes).
#[inline(always)]
pub fn needs_refresh(from: Square, to: Square, perspective: Color) -> bool {
    (from.file() >= 4) != (to.file() >= 4) || bucket(from, perspective) != bucket(to, perspective)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mirrored_kings_share_their_bucket() {
        // e1 is d1 mirrored, for White; e8 is the same for Black.
        assert_eq!(
            bucket(Square(4), Color::White),
            bucket(Square(3), Color::White)
        );
        assert_eq!(
            bucket(Square(60), Color::Black),
            bucket(Square(59), Color::Black)
        );
        // Ranks 5-8 fold onto rank 4.
        assert_eq!(
            bucket(Square(24), Color::White),
            bucket(Square(56), Color::White)
        );
        let all: std::collections::HashSet<usize> =
            (0..64).map(|s| bucket(Square(s), Color::White)).collect();
        assert_eq!(all.len(), super::super::KING_BUCKET_COUNT);
    }

    /// In a folded bucket, a king on the same square is a different feature for each side:
    /// White's king on a4 or a5 is in bucket 12, and Black's may stand on a5.
    #[test]
    fn the_kings_keep_their_own_planes() {
        let (a4, a5) = (Square(24), Square(32));
        let own = feature_index(Color::White, PieceType::King, a5, a5, Color::White);
        let theirs = feature_index(Color::Black, PieceType::King, a5, a4, Color::White);
        assert_eq!(bucket(a4, Color::White), bucket(a5, Color::White));
        assert_ne!(own, theirs);
    }

    #[test]
    fn a_king_crossing_the_middle_or_a_bucket_refreshes() {
        // d1 → e1 crosses the middle; a1 → b1 changes bucket; a5 → a6 stays in bucket 12.
        assert!(needs_refresh(Square(3), Square(4), Color::White));
        assert!(needs_refresh(Square(0), Square(1), Color::White));
        assert!(!needs_refresh(Square(32), Square(40), Color::White));
    }
}
