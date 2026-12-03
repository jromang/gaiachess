//! A game's review: each move judged against the engine's view of the position before
//! and after it, each side's accuracy, the moments that decided the game.
//!
//! The formulas are lichess's, so that the verdicts read the same as there: a move is
//! judged by what it costs in chances between people — 5, 10 and 15 points lost make an
//! inaccuracy, a mistake, a blunder. Letting a mate in, or letting one go, is a blunder
//! whatever the figures; and nothing is a blunder for a side already lost, or one that
//! still wins after its move.

use crate::position::Position;
use crate::types::{Color, Move, is_mate_score, is_tb_score};

/// Centipawns are capped here: past it, the game is decided and more says nothing.
pub const CP_CAP: i32 = 1000;

const INACCURACY: f64 = 5.0;
const MISTAKE: f64 = 10.0;
const BLUNDER: f64 = 15.0;
/// A side under these chances was lost anyway, and under the second beyond saving: what it
/// then drops is a mistake at most, or an inaccuracy. The same from the top for a side that
/// still wins after its move.
const LOST: f64 = 10.0;
const BEYOND_SAVING: f64 = 3.0;

/// The engine's view of one position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seen {
    /// White's centipawns, capped at [`CP_CAP`].
    pub white_cp: i32,
    /// The side with a forced mate, if any.
    pub mate: Option<Color>,
    /// The move the engine would play; `None` where the game is over.
    pub best: Option<Move>,
}

impl Seen {
    /// From a search of `pos`: its score for the side to move, in the engine's units.
    pub fn from_search(pos: &Position, score: i32, best: Move) -> Seen {
        let us = pos.side_to_move;
        let sign = if us == Color::White { 1 } else { -1 };
        let (cp, mate) = if is_mate_score(score) || is_tb_score(score) {
            let winner = if score > 0 { us } else { !us };
            let cp = if winner == Color::White { CP_CAP } else { -CP_CAP };
            (cp, is_mate_score(score).then_some(winner))
        } else {
            (sign * crate::wdl::to_cp(score, pos).clamp(-CP_CAP, CP_CAP), None)
        };
        Seen {
            white_cp: cp,
            mate,
            best: (best != Move::NONE).then_some(best),
        }
    }

    /// A position where the game is over: mated, or drawn.
    pub fn ended(pos: &Position) -> Seen {
        let mated = pos.in_check().then_some(pos.side_to_move);
        Seen {
            white_cp: match mated {
                Some(Color::White) => -CP_CAP,
                Some(Color::Black) => CP_CAP,
                None => 0,
            },
            mate: mated.map(|c| !c),
            best: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Judgment {
    Inaccuracy,
    Mistake,
    Blunder,
}

impl Judgment {
    pub fn symbol(self) -> &'static str {
        match self {
            Judgment::Inaccuracy => "?!",
            Judgment::Mistake => "?",
            Judgment::Blunder => "??",
        }
    }

    fn from_loss(loss: f64) -> Option<Judgment> {
        match loss {
            l if l >= BLUNDER => Some(Judgment::Blunder),
            l if l >= MISTAKE => Some(Judgment::Mistake),
            l if l >= INACCURACY => Some(Judgment::Inaccuracy),
            _ => None,
        }
    }
}

/// What the review says about one move.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoveReview {
    pub mover: Color,
    /// The mover's chances between people before and after the move, in percent.
    pub before: f64,
    pub after: f64,
    /// Lichess's move accuracy.
    pub accuracy: f64,
    pub judgment: Option<Judgment>,
    /// What the engine would have played, when it is not the move made.
    pub better: Option<Move>,
    /// One of the moments that decided the game.
    pub key: bool,
}

/// The review of a whole game.
#[derive(Clone, Debug, PartialEq)]
pub struct Report {
    /// One per move of the game.
    pub moves: Vec<MoveReview>,
    /// White's chances along the game, before the first move then after each one.
    pub white_chances: Vec<f64>,
    /// Each side's accuracy, White first.
    pub accuracy: [Option<f64>; 2],
    /// Each side's inaccuracies, mistakes and blunders, White first.
    pub counts: [[usize; 3]; 2],
}

/// The chances between people, in percent, for the side whose centipawns these are
/// (lichess's formula).
pub fn win_percent(cp: i32) -> f64 {
    let cp = f64::from(cp.clamp(-CP_CAP, CP_CAP));
    50.0 + 50.0 * (2.0 / (1.0 + (-0.003_682_08 * cp).exp()) - 1.0)
}

fn for_side(white: f64, side: Color) -> f64 {
    if side == Color::White { white } else { 100.0 - white }
}

/// Lichess's move accuracy, from the chances before and after the move.
pub fn move_accuracy(before: f64, after: f64) -> f64 {
    if after >= before {
        return 100.0;
    }
    let raw = 103.166_810_071_164_9 * (-0.043_544_153_867_539_51 * (before - after)).exp()
        - 3.166_924_740_191_411;
    // +1: lichess's allowance for the uncertainty of the evaluations.
    (raw + 1.0).clamp(0.0, 100.0)
}

fn judge(before: &Seen, after: &Seen, mover: Color, was: f64, now: f64) -> Option<Judgment> {
    let mated = after.mate == Some(!mover) && before.mate != Some(!mover);
    let let_go = before.mate == Some(mover) && after.mate != Some(mover);
    let judgment = if mated || let_go {
        Some(Judgment::Blunder)
    } else {
        Judgment::from_loss(was - now)
    };
    let at_most = if was < BEYOND_SAVING || now > 100.0 - BEYOND_SAVING {
        Judgment::Inaccuracy
    } else if was < LOST || now > 100.0 - LOST {
        Judgment::Mistake
    } else {
        Judgment::Blunder
    };
    judgment.map(|j| j.min(at_most))
}

/// The review of `moves`, played from `start`, given the engine's view of every position:
/// `seen[i]` is the position after `i` moves, so there is one more than there are moves.
pub fn report(start: &Position, moves: &[Move], seen: &[Seen]) -> Report {
    debug_assert_eq!(seen.len(), moves.len() + 1, "one view per position");
    let mut mover = start.side_to_move;
    let white_chances: Vec<f64> = seen.iter().map(|s| win_percent(s.white_cp)).collect();
    let mut reviews = Vec::with_capacity(moves.len());
    for (i, &played) in moves.iter().enumerate() {
        let before = for_side(white_chances[i], mover);
        let after = for_side(white_chances[i + 1], mover);
        let engine = seen[i].best;
        let judgment = if engine == Some(played) {
            None
        } else {
            judge(&seen[i], &seen[i + 1], mover, before, after)
        };
        reviews.push(MoveReview {
            mover,
            before,
            after,
            accuracy: move_accuracy(before, after),
            judgment,
            better: engine.filter(|&m| m != played && judgment.is_some()),
            key: false,
        });
        mover = !mover;
    }
    mark_key_moments(&mut reviews);
    let accuracy = [Color::White, Color::Black].map(|c| game_accuracy(&reviews, &white_chances, c));
    let counts = [Color::White, Color::Black].map(|c| {
        let own = || reviews.iter().filter(move |m| m.mover == c);
        [Judgment::Inaccuracy, Judgment::Mistake, Judgment::Blunder]
            .map(|j| own().filter(|m| m.judgment == Some(j)).count())
    });
    Report {
        moves: reviews,
        white_chances,
        accuracy,
        counts,
    }
}

/// The moves that decided the game: the worst mistakes, at most one in ten moves and
/// between three and seven of them.
fn mark_key_moments(moves: &mut [MoveReview]) {
    let wanted = (moves.len() / 10).clamp(3, 7);
    let mut ranked: Vec<(f64, usize)> = moves
        .iter()
        .enumerate()
        .filter(|(_, m)| m.judgment.is_some())
        .map(|(i, m)| (m.before - m.after, i))
        .collect();
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    for &(_, i) in ranked.iter().take(wanted) {
        moves[i].key = true;
    }
}

/// Lichess's game accuracy: the mean of a volatility-weighted mean and the harmonic mean
/// of the move accuracies. Moves in sharp phases weigh more; one bad move weighs a lot.
fn game_accuracy(moves: &[MoveReview], whites: &[f64], color: Color) -> Option<f64> {
    if moves.is_empty() {
        return None;
    }
    let window = (moves.len() / 10).clamp(2, 8);
    let k = window.min(whites.len());
    let mut windows: Vec<&[f64]> = vec![&whites[..k]; k.saturating_sub(2)];
    windows.extend(whites.windows(k));
    let weight = |i: usize| windows.get(i).map_or(0.5, |w| std_dev(w).clamp(0.5, 12.0));
    let own: Vec<(f64, f64)> = moves
        .iter()
        .enumerate()
        .filter(|(_, m)| m.mover == color)
        .map(|(i, m)| (m.accuracy, weight(i)))
        .collect();
    if own.is_empty() {
        return None;
    }
    let total: f64 = own.iter().map(|&(_, w)| w).sum();
    let weighted = own.iter().map(|&(a, w)| a * w).sum::<f64>() / total;
    let harmonic = own.len() as f64 / own.iter().map(|&(a, _)| 1.0 / a.max(0.001)).sum::<f64>();
    Some((weighted + harmonic) / 2.0)
}

fn std_dev(values: &[f64]) -> f64 {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::play::game::GameState;

    fn seen(white_cp: i32, best: Option<Move>) -> Seen {
        Seen {
            white_cp,
            mate: None,
            best,
        }
    }

    #[test]
    fn the_chances_and_the_accuracy_follow_lichess() {
        assert!((win_percent(0) - 50.0).abs() < 1e-9);
        assert!(win_percent(300) > 74.0 && win_percent(300) < 76.0);
        assert_eq!(move_accuracy(60.0, 70.0), 100.0);
        assert!(move_accuracy(60.0, 59.0) > 96.0);
        assert!(move_accuracy(70.0, 30.0) < 20.0);
    }

    #[test]
    fn a_dropped_piece_is_a_blunder_and_the_engines_move_is_offered() {
        // 1.e4 e5 2.Qh5 Ke7?? — the last move throws the game away.
        let mut g = GameState::new();
        let mut moves = Vec::new();
        for text in ["e2e4", "e7e5", "d1h5", "e8e7"] {
            let m = crate::uci::parse_uci_move(&g.pos, text).unwrap();
            g.play(m);
            moves.push(m);
        }
        let start = Position::from_fen(crate::play::game::STARTPOS).unwrap();
        let other = Move::NULL;
        let views = [
            seen(30, Some(moves[0])),
            seen(30, Some(moves[1])),
            seen(30, Some(other)),
            seen(-40, Some(other)),
            seen(600, None),
        ];
        let r = report(&start, &moves, &views);
        assert_eq!(r.moves[0].judgment, None, "the engine's own move");
        assert_eq!(r.moves[3].judgment, Some(Judgment::Blunder));
        assert_eq!(r.moves[3].better, Some(other));
        assert!(r.moves[3].key, "the blunder is a key moment");
        assert_eq!(r.counts[1], [0, 0, 1]);
        let (white, black) = (r.accuracy[0].unwrap(), r.accuracy[1].unwrap());
        assert!(white > black, "{white} > {black}");
    }

    #[test]
    fn nothing_is_a_blunder_for_a_side_already_lost() {
        let lost = Seen { white_cp: -900, mate: None, best: Some(Move::NULL) };
        let worse = Seen { white_cp: -1000, mate: None, best: None };
        let was = for_side(win_percent(lost.white_cp), Color::White);
        let now = for_side(win_percent(worse.white_cp), Color::White);
        let j = judge(&lost, &worse, Color::White, was, now);
        assert!(j.is_none() || j == Some(Judgment::Inaccuracy), "{j:?}");
    }
}
