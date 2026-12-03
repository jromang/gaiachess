//! [Zobrist hashing](https://www.chessprogramming.org/Zobrist_Hashing) for chess positions.
//!
//! Maps positions to near-unique `u64` hash keys by XOR-combining random numbers
//! for each piece placement, castling right, en passant file, and side to move.
//! XOR is its own inverse, enabling
//! [incremental updates](https://www.chessprogramming.org/Incremental_Updates)
//! during make/unmake.
//!
//! All 793 keys are computed at compile time via SplitMix64 PRNG.

/// Pre-computed random keys for all Zobrist components.
pub struct Zobrist {
    /// `pieces[pc][sq]` — key for piece `pc` on square `sq`.
    /// 12 piece-color combinations x 64 squares = 768 keys.
    pub pieces: [[u64; 64]; 12],
    /// `ep[file]` — key for en passant on the given file (0..7).
    pub ep: [u64; 8],
    /// `castling[rights]` — key for the 4-bit castling rights value (0..15).
    pub castling: [u64; 16],
    /// Key XOR'd when it is Black's turn to move.
    pub side: u64,
}

// 768 + 8 + 16 + 1 = 793 u64 values
const ZOBRIST_COUNT: usize = 793;

/// Global compile-time Zobrist keys (793 values, deterministic from a fixed seed).
pub const ZOBRIST: Zobrist = {
    const SEED: u64 = 0xFFAA_B58C_5833_FE89u64;
    const INCREMENT: u64 = 0x9E37_79B9_7F4A_7C15;

    let mut values = [0u64; ZOBRIST_COUNT];
    let mut state = SEED;

    let mut i = 0;
    while i < ZOBRIST_COUNT {
        state = state.wrapping_add(INCREMENT);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        values[i] = z ^ (z >> 31);
        i += 1;
    }

    // Copy flat array into struct fields (avoids transmute)
    let mut pieces = [[0u64; 64]; 12];
    let mut idx = 0;
    let mut pc = 0;
    while pc < 12 {
        let mut sq = 0;
        while sq < 64 {
            pieces[pc][sq] = values[idx];
            idx += 1;
            sq += 1;
        }
        pc += 1;
    }

    let mut ep = [0u64; 8];
    let mut f = 0;
    while f < 8 {
        ep[f] = values[idx];
        idx += 1;
        f += 1;
    }

    let mut castling = [0u64; 16];
    let mut c = 0;
    while c < 16 {
        castling[c] = values[idx];
        idx += 1;
        c += 1;
    }

    let side = values[idx];

    Zobrist {
        pieces,
        ep,
        castling,
        side,
    }
};

/// Number of fifty-move buckets mixed into the transposition-table key.
pub const FIFTY_BUCKETS: usize = 16;

/// Fifty-move bucket of a halfmove clock: one per 8 plies from the 16th on, the
/// first 16 plies sharing bucket 0. Two positions that differ only by their clock
/// stay one entry within a bucket, so an entry is never replayed far from where it
/// was searched: a cutoff stored with the fifty-move limit out of sight would
/// otherwise come back unchanged when the limit is a few plies away
/// (graph history interaction).
#[inline]
pub const fn fifty_bucket(halfmove_clock: u8) -> usize {
    let bucket = (halfmove_clock.saturating_sub(8) / 8) as usize;
    if bucket < FIFTY_BUCKETS {
        bucket
    } else {
        FIFTY_BUCKETS - 1
    }
}

/// Highest halfmove clock of bucket 0. Up to it the fifty-move key is zero, so the
/// transposition-table key is the plain Zobrist key: `Position::tt_key` and
/// `child_tt_key` skip the bucket arithmetic there, which is most nodes.
pub const FIFTY_PLAIN_MAX: u8 = 15;
const _: () = assert!(fifty_bucket(FIFTY_PLAIN_MAX) == 0);
const _: () = assert!(fifty_bucket(FIFTY_PLAIN_MAX + 1) == 1);
const _: () = assert!(FIFTY_KEYS[0] == 0);

/// Keys XOR'd into the transposition-table key per fifty-move bucket. Bucket 0 is
/// zero: early in its fifty-move window a position keeps its plain Zobrist key.
/// Drawn from their own SplitMix64 stream, so the board keys above do not move.
pub const FIFTY_KEYS: [u64; FIFTY_BUCKETS] = {
    const SEED: u64 = 0x5EED_F1F7_7E50_C10C;
    const INCREMENT: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut keys = [0u64; FIFTY_BUCKETS];
    let mut state = SEED;
    let mut i = 1;
    while i < FIFTY_BUCKETS {
        state = state.wrapping_add(INCREMENT);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        keys[i] = z ^ (z >> 31);
        i += 1;
    }
    keys
};

/// Key XOR'd into the transposition-table key for a halfmove clock.
#[inline]
pub const fn fifty_key(halfmove_clock: u8) -> u64 {
    FIFTY_KEYS[fifty_bucket(halfmove_clock)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zobrist_nonzero() {
        // All piece keys should be non-zero
        for pc in 0..12 {
            for sq in 0..64 {
                assert_ne!(ZOBRIST.pieces[pc][sq], 0);
            }
        }
        assert_ne!(ZOBRIST.side, 0);
    }

    #[test]
    fn test_zobrist_unique() {
        // Spot-check: first few keys should all be different
        let a = ZOBRIST.pieces[0][0];
        let b = ZOBRIST.pieces[0][1];
        let c = ZOBRIST.pieces[1][0];
        assert_ne!(a, b);
        assert_ne!(a, c);
        assert_ne!(b, c);
    }

    #[test]
    fn test_zobrist_deterministic() {
        // Recompute a few values to ensure determinism
        let seed: u64 = 0xFFAA_B58C_5833_FE89;
        let inc: u64 = 0x9E37_79B9_7F4A_7C15;
        let state = seed.wrapping_add(inc);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z = z ^ (z >> 31);
        assert_eq!(z, ZOBRIST.pieces[0][0]);
    }

    #[test]
    fn fifty_buckets_change_every_eight_plies_from_the_sixteenth() {
        for hmc in 0..16u8 {
            assert_eq!(fifty_bucket(hmc), 0, "clock {hmc}");
            assert_eq!(fifty_key(hmc), 0, "clock {hmc} keeps the plain key");
        }
        assert_eq!(fifty_bucket(16), 1);
        assert_eq!(fifty_bucket(23), 1);
        assert_eq!(fifty_bucket(24), 2);
        assert_eq!(fifty_bucket(100), 11);
        assert_eq!(fifty_bucket(255), FIFTY_BUCKETS - 1);
        for b in 1..FIFTY_BUCKETS {
            assert_ne!(FIFTY_KEYS[b], 0, "bucket {b}");
            for c in 1..b {
                assert_ne!(FIFTY_KEYS[b], FIFTY_KEYS[c], "buckets {b} and {c}");
            }
        }
    }
}
