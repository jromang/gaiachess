//! How long a weakened Gaia takes over a move when there is a clock.
//!
//! Below full strength the search is bounded by depth and answers at once; against a
//! clock, a move played instantly feels like no opponent at all. So the move found is
//! held for the time a player might take: little in the opening, more in the middlegame,
//! hardly any for a forced move or a recapture, longer when there is much to choose from,
//! longer for a strong player than for a beginner, and never twice the same — but always
//! within the clock. The search itself is not touched: only when the move is shown.

/// What the moment is like for the side about to move.
#[derive(Clone, Copy, Debug)]
pub struct Moment {
    /// Time left and the increment, in milliseconds.
    pub remaining_ms: u64,
    pub increment_ms: u64,
    /// The move number about to be played (1 for the first).
    pub fullmove: u32,
    /// How many legal moves there are.
    pub legal: usize,
    /// The move takes back a piece just taken.
    pub recapture: bool,
    /// The side to move is in check.
    pub in_check: bool,
    /// The move came from the opening book.
    pub book: bool,
    /// Gaia's level, 1 to 19.
    pub level: u8,
}

/// Never less than this is kept on the clock.
const RESERVE_MS: u64 = 1500;
/// Never more than this share of the time left goes into one move.
const MOST_OF_REMAINING: f64 = 0.15;

/// A uniform number in [0, 1) from a seed.
fn unit(seed: u64) -> f64 {
    let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

/// The time to hold the move, in milliseconds, for that moment and a seed drawn for it.
pub fn think_ms(m: &Moment, seed: u64) -> u64 {
    debug_assert!((1..=20).contains(&m.level));
    let remaining = m.remaining_ms as f64;
    let increment = m.increment_ms as f64;
    // The moves still to play, as players budget them: many early, fewer later.
    let horizon = (40.0 - f64::from(m.fullmove) * 0.4).clamp(18.0, 40.0);
    let mut t = remaining / horizon + increment * 0.8;

    // The phase: the opening is played from memory, the middlegame thought over.
    t *= match m.fullmove {
        0..=6 => 0.2,
        7..=12 => 0.5,
        13..=40 => 0.85,
        _ => 0.7,
    };
    if m.book {
        t *= 0.4;
    }
    // Some moves need no thinking.
    if m.legal == 1 {
        t *= 0.08;
    } else if m.recapture {
        t *= 0.3;
    } else if m.in_check {
        t *= 0.55;
    }
    // More to choose from, more to weigh.
    t *= (m.legal.max(1) as f64 / 30.0).powf(0.35);
    // Beginners move quickly; strong players take their time.
    t *= 0.55 + 0.035 * f64::from(m.level);
    // Never twice the same: a log-normal spread, the sum of three uniforms standing in
    // for a normal draw.
    let normal = (unit(seed) + unit(seed ^ 0xa5a5) + unit(seed ^ 0x5a5a)) * 2.0 - 3.0;
    t *= (0.45 * normal).exp().clamp(0.35, 2.8);

    // Within the clock, whatever the above says.
    let cap = (remaining * MOST_OF_REMAINING).min((remaining - RESERVE_MS as f64).max(0.0));
    t.clamp(0.0, cap.max(0.0)) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn moment() -> Moment {
        Moment {
            remaining_ms: 600_000,
            increment_ms: 5_000,
            fullmove: 20,
            legal: 35,
            recapture: false,
            in_check: false,
            book: false,
            level: 12,
        }
    }

    fn mean(m: &Moment) -> f64 {
        (0..400).map(|s| think_ms(m, s) as f64).sum::<f64>() / 400.0
    }

    #[test]
    fn a_middlegame_move_takes_seconds_and_never_the_same_time() {
        let m = moment();
        let average = mean(&m);
        assert!(average > 8_000.0 && average < 40_000.0, "{average}");
        let times: std::collections::HashSet<u64> = (0..50).map(|s| think_ms(&m, s)).collect();
        assert!(times.len() > 40, "spread out");
    }

    #[test]
    fn the_opening_forced_moves_and_recaptures_go_quickly() {
        let middle = mean(&moment());
        let opening = mean(&Moment { fullmove: 3, book: true, ..moment() });
        let forced = mean(&Moment { legal: 1, ..moment() });
        let recapture = mean(&Moment { recapture: true, ..moment() });
        assert!(opening < middle * 0.2, "{opening} {middle}");
        assert!(forced < middle * 0.15, "{forced}");
        assert!(recapture < middle * 0.5, "{recapture}");
        let strong = mean(&Moment { level: 19, ..moment() });
        let beginner = mean(&Moment { level: 1, ..moment() });
        assert!(beginner < strong, "{beginner} {strong}");
    }

    #[test]
    fn the_clock_is_never_overstepped() {
        for remaining in [0u64, 500, 1_500, 3_000, 20_000, 60_000] {
            for seed in 0..200 {
                let m = Moment { remaining_ms: remaining, increment_ms: 0, ..moment() };
                let t = think_ms(&m, seed);
                assert!(t as f64 <= remaining as f64 * MOST_OF_REMAINING + 1.0, "{remaining} {t}");
                assert!(t + RESERVE_MS.min(remaining) <= remaining.max(t), "{remaining} {t}");
            }
        }
    }
}
