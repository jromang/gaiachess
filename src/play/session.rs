//! A game against Gaia, for the front-ends that play one (the studio, the console): the moves, whose turn it is, the engine asked at the right
//! moments, the clocks, take-backs and their undoing, the hint, a draw offered, a game
//! resigned, and what is kept of it all to take it up again at the next start.

use std::time::Instant;

use crate::play::clock::{Clocks, TimeControl};
use crate::play::engine::{Engine, MAX_LEVEL, Thought, level_limits};
use crate::play::uci_engine::{EngineOptions, GameEngine};
use crate::play::game::{self, GameState, Outcome};
use crate::play::san;
use crate::position::Position;
use crate::timeman::SearchLimits;
use crate::types::{Color, Move};

/// The clocks offered, in seconds: none, then base and increment.
pub const CONTROLS: [Option<(u32, u32)>; 5] = [None, Some((300, 3)), Some((600, 5)), Some((900, 10)), Some((1800, 0))];

/// How a game ended, all reasons together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    Checkmate(Color),
    Stalemate,
    /// Repetition, fifty moves, insufficient material.
    Rule,
    Flag(Color),
    Resigned(Color),
    Agreed,
}

impl End {
    /// The side that won; `None` for a draw.
    pub fn winner(self) -> Option<Color> {
        match self {
            End::Checkmate(c) => Some(c),
            End::Flag(c) | End::Resigned(c) => Some(!c),
            End::Stalemate | End::Rule | End::Agreed => None,
        }
    }
}

/// What a new game is played with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "gui-studio", derive(serde::Serialize, serde::Deserialize))]
pub struct Setup {
    /// `None`: drawn at random.
    pub white: Option<bool>,
    pub level: u8,
    /// An index into [`CONTROLS`].
    pub control: usize,
}

impl Default for Setup {
    fn default() -> Setup {
        Setup {
            white: Some(true),
            // Full strength unless asked otherwise: the studio and the console open on
            // Gaia as it is (the pixel-art interface keeps its gentler rung).
            level: MAX_LEVEL,
            control: 0,
        }
    }
}

/// What is kept of a game to take it up again.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "gui-studio", derive(serde::Serialize, serde::Deserialize))]
pub struct Saved {
    pub start_fen: String,
    /// In coordinates.
    pub moves: Vec<String>,
    pub human_white: bool,
    pub level: u8,
    pub control: usize,
    pub clocks_ms: [u64; 2],
    pub resigned: Option<bool>,
    pub agreed: bool,
}

/// What the engine is busy with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Asked {
    Nothing,
    /// Its move, in the position of that many plies.
    Move(usize),
    /// A hint for the player, in the position of that many plies.
    Hint(usize),
    /// The review's view of the position after that many plies.
    Review(usize),
}

/// How deep the review searches each position: deep enough to see what a move throws
/// away, shallow enough that a whole game takes seconds.
const REVIEW_DEPTH: i32 = 12;

pub struct Session {
    pub game: GameState,
    pub human: Color,
    pub level: u8,
    pub control: usize,
    pub clocks: Clocks,
    engine: Box<dyn GameEngine>,
    /// Whether the engine may think on the player's time (at full strength).
    pub ponder_enabled: bool,
    /// Whether full strength opens from the book too, for variety (the studio's choice;
    /// off for the console and the tests, where full strength is the bare engine).
    pub variety_book: bool,
    asked: Asked,
    /// The hint shown, until the position changes.
    pub hint: Option<Move>,
    /// Moves taken back, the last one first to come back.
    redo: Vec<Move>,
    pub resigned: Option<Color>,
    pub agreed: bool,
    /// The engine's last score, from its own side; for weighing a draw offer.
    engine_score: Option<i32>,
    seed: u64,
    /// A draw just refused, and when: the interface says so for a moment.
    pub declined: Option<Instant>,
    /// The engine's view of each position so far while a review runs, and the review once
    /// it is done.
    review_seen: Vec<crate::play::review::Seen>,
    pub review: Option<crate::play::review::Report>,
    /// When the engine was asked for its move, and the move it found, held until a player
    /// would have finished thinking (below full strength, with a clock).
    asked_at: Instant,
    held: Option<(Thought, Instant)>,
}

fn time_control(control: usize) -> TimeControl {
    match CONTROLS.get(control).copied().flatten() {
        Some((base_s, inc_s)) => TimeControl::Fischer { base_s, inc_s },
        None => TimeControl::Unlimited,
    }
}

fn fresh_seed() -> u64 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x9e37_79b9_7f4a_7c15);
    // A splitmix step, so that two games started in the same second still differ.
    let mut z = nanos.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

impl Session {
    pub fn new(setup: Setup) -> Session {
        Session::from_game(GameState::new(), setup)
    }

    /// A game from `game` as it stands, with that setup's level and clock, against the
    /// engine kept in this process.
    pub fn from_game(game: GameState, setup: Setup) -> Session {
        Session::with_engine(game, setup, Box::new(Engine::spawn()))
    }

    /// The same against a given engine: the studio's plays through UCI.
    pub fn with_engine(game: GameState, setup: Setup, engine: Box<dyn GameEngine>) -> Session {
        let seed = fresh_seed();
        let white = setup.white.unwrap_or(seed & 1 == 0);
        let level = setup.level.clamp(1, MAX_LEVEL);
        let mut engine = engine;
        engine.new_game();
        Session {
            game,
            human: if white { Color::White } else { Color::Black },
            level,
            control: setup.control.min(CONTROLS.len() - 1),
            clocks: Clocks::new(time_control(setup.control)),
            engine,
            ponder_enabled: true,
            variety_book: false,
            asked: Asked::Nothing,
            hint: None,
            redo: Vec::new(),
            resigned: None,
            agreed: false,
            engine_score: None,
            seed,
            declined: None,
            review_seen: Vec::new(),
            review: None,
            asked_at: Instant::now(),
            held: None,
        }
    }

    /// A game taken up again; `None` if what was kept no longer reads.
    pub fn restore(saved: &Saved) -> Option<Session> {
        Session::restore_with(saved, Box::new(Engine::spawn()))
    }

    /// The same against a given engine.
    pub fn restore_with(saved: &Saved, engine: Box<dyn GameEngine>) -> Option<Session> {
        let mut game = GameState::from_fen(&saved.start_fen)?;
        for text in &saved.moves {
            let m = crate::uci::parse_uci_move(&game.pos, text)?;
            if !game.legal.contains(&m) {
                return None;
            }
            game.play(m);
        }
        let setup = Setup {
            white: Some(saved.human_white),
            level: saved.level,
            control: saved.control,
        };
        let mut s = Session::with_engine(game, setup, engine);
        s.clocks.set_remaining_ms(saved.clocks_ms[0], saved.clocks_ms[1]);
        s.resigned = saved
            .resigned
            .map(|white| if white { Color::White } else { Color::Black });
        s.agreed = saved.agreed;
        Some(s)
    }

    pub fn saved(&self) -> Saved {
        Saved {
            start_fen: self.game.start_fen.clone(),
            moves: self.game.moves.iter().map(|m| m.to_uci()).collect(),
            human_white: self.human == Color::White,
            level: self.level,
            control: self.control,
            clocks_ms: [
                self.clocks.remaining_ms(Color::White),
                self.clocks.remaining_ms(Color::Black),
            ],
            resigned: self.resigned.map(|c| c == Color::White),
            agreed: self.agreed,
        }
    }

    pub fn setup(&self) -> Setup {
        Setup {
            white: Some(self.human == Color::White),
            level: self.level,
            control: self.control,
        }
    }

    pub fn end(&self) -> Option<End> {
        if let Some(loser) = self.resigned {
            return Some(End::Resigned(loser));
        }
        if self.agreed {
            return Some(End::Agreed);
        }
        self.game.outcome.map(|o| match o {
            Outcome::Checkmate(c) => End::Checkmate(c),
            Outcome::Stalemate => End::Stalemate,
            Outcome::Draw => End::Rule,
            Outcome::Flag(c) => End::Flag(c),
        })
    }

    pub fn humans_turn(&self) -> bool {
        self.end().is_none() && self.game.pos.side_to_move == self.human
    }

    pub fn engine_thinking(&self) -> bool {
        matches!(self.asked, Asked::Move(_))
    }

    pub fn hint_pending(&self) -> bool {
        matches!(self.asked, Asked::Hint(_))
    }

    /// The engine's budget for its move.
    fn budget(&self) -> SearchLimits {
        let us = self.game.pos.side_to_move;
        let clock = self
            .clocks
            .enabled()
            .then(|| (self.clocks.remaining_ms(us), self.clocks.increment_ms()));
        SearchLimits {
            ponder_allowed: self.level == MAX_LEVEL && self.ponder_enabled,
            ..level_limits(self.level, clock)
        }
    }

    /// Runs the clocks and the engine; called every frame. True when something changed
    /// that the screen should show.
    pub fn tick(&mut self) -> bool {
        let mut changed = false;
        self.engine.tick();
        if self.end().is_none() {
            let side = self.game.pos.side_to_move;
            if let Some(loser) = self.clocks.tick(side, !self.game.moves.is_empty() || side != self.human) {
                self.engine.abort();
                self.asked = Asked::Nothing;
                self.game.flag(loser);
                return true;
            }
        }
        let plies = self.game.moves.len();
        match self.asked {
            Asked::Nothing => {
                if self.end().is_none() && self.game.pos.side_to_move != self.human {
                    // At full strength the engine keeps out of the book; the game takes a
                    // line from it itself, so that no two games open alike.
                    if self.variety_book
                        && self.level >= MAX_LEVEL
                        && let Some(m) = crate::book::variety_choice(&self.game.pos)
                        && self.game.legal.contains(&m)
                    {
                        self.engine.abort();
                        let thought = Thought { best: m, score: None, ponder: None };
                        changed |= self.play_engine_move(thought);
                        return changed;
                    }
                    if !self.engine.ponderhit(&self.game.pos) {
                        let limits = self.budget();
                        self.engine.think(&self.game.start_fen, &self.game.pos, &self.game.moves, limits, self.level, self.seed);
                    }
                    self.asked = Asked::Move(plies);
                    self.asked_at = Instant::now();
                    self.held = None;
                }
            }
            Asked::Move(at) => {
                if at != plies || self.end().is_some() {
                    self.engine.abort();
                    self.asked = Asked::Nothing;
                    self.held = None;
                } else if let Some((thought, ready)) = self.held {
                    if Instant::now() >= ready {
                        self.held = None;
                        self.asked = Asked::Nothing;
                        changed |= self.play_engine_move(thought);
                    }
                } else if let Some(thought) = self.engine.poll() {
                    let ready = self.asked_at + std::time::Duration::from_millis(self.think_ms(&thought));
                    if Instant::now() < ready {
                        self.held = Some((thought, ready));
                    } else {
                        self.asked = Asked::Nothing;
                        changed |= self.play_engine_move(thought);
                    }
                }
            }
            Asked::Review(at) => {
                if let Some(thought) = self.engine.poll() {
                    let (pos, _) = self.position_at(at);
                    let seen = crate::play::review::Seen::from_search(
                        &pos,
                        thought.score.unwrap_or(0),
                        thought.best,
                    );
                    self.review_seen.push(seen);
                    self.asked = Asked::Nothing;
                    self.review_next();
                    changed = true;
                }
            }
            Asked::Hint(at) => {
                if at != plies || self.end().is_some() {
                    self.engine.abort();
                    self.asked = Asked::Nothing;
                } else if let Some(thought) = self.engine.poll() {
                    self.asked = Asked::Nothing;
                    if self.game.legal.contains(&thought.best) {
                        self.hint = Some(thought.best);
                        changed = true;
                    }
                }
            }
        }
        changed
    }

    /// Plays the engine's move; false if it is not one.
    fn play_engine_move(&mut self, thought: Thought) -> bool {
        if thought.best == Move::NONE || !self.game.legal.contains(&thought.best) {
            return false;
        }
        self.engine_score = thought.score;
        let mover = self.game.pos.side_to_move;
        self.game.play(thought.best);
        self.clocks.on_move_played(mover);
        self.redo.clear();
        self.hint = None;
        self.ponder(&thought);
        true
    }

    /// How long a player would take over this move: below full strength and with a clock
    /// only, since full strength spends its own time and an untimed game has none to show.
    fn think_ms(&self, thought: &Thought) -> u64 {
        if self.level >= MAX_LEVEL || !self.clocks.enabled() {
            return 0;
        }
        let pos = &self.game.pos;
        let us = pos.side_to_move;
        let to = thought.best.to_sq();
        let recapture = self
            .game
            .moves
            .last()
            .is_some_and(|last| last.lands_on() == to && pos.piece_on(to) != crate::types::Piece::NONE);
        let moment = crate::play::tempo::Moment {
            remaining_ms: self.clocks.remaining_ms(us),
            increment_ms: self.clocks.increment_ms(),
            fullmove: (pos.game_ply() / 2 + 1) as u32,
            legal: self.game.legal.len(),
            recapture,
            in_check: pos.in_check(),
            book: thought.score.is_none(),
            level: self.level,
        };
        let seed = self.seed ^ (self.game.moves.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        crate::play::tempo::think_ms(&moment, seed)
    }

    /// Sets the engine thinking on the player's time about the reply it expects, at full
    /// strength only: every other level is bounded by depth and answers at once, and must
    /// stay the same opponent on every machine.
    fn ponder(&mut self, thought: &Thought) {
        if self.level != MAX_LEVEL || self.end().is_some() || !self.ponder_enabled {
            return;
        }
        let Some(expected) = thought.ponder else { return };
        if !game::is_legal(&self.game.pos, expected) {
            return;
        }
        let mut pos = self.game.pos.clone();
        pos.make_move(expected);
        pos.rebase_history();
        let mut moves = self.game.moves.clone();
        moves.push(expected);
        let clock = self.clocks.enabled().then(|| {
            let engine = !self.human;
            (self.clocks.remaining_ms(engine), self.clocks.increment_ms())
        });
        let limits = SearchLimits {
            ponder_allowed: true,
            ..level_limits(self.level, clock)
        };
        self.engine.ponder(&self.game.start_fen, &pos, &moves, limits, self.level, self.seed);
    }

    /// Starts the review of a finished game: the engine looks at every position, one
    /// after the other, and the report is made when it has seen them all.
    pub fn start_review(&mut self) {
        if self.end().is_none() || self.review.is_some() || self.reviewing() {
            return;
        }
        self.engine.abort();
        self.review_seen.clear();
        self.review_next();
    }

    /// Whether a review is under way, and how far it has gone, from 0 to 1.
    pub fn reviewing(&self) -> bool {
        matches!(self.asked, Asked::Review(_))
    }

    pub fn review_progress(&self) -> f32 {
        self.review_seen.len() as f32 / (self.game.moves.len() + 1) as f32
    }

    /// Asks about the next position the review has not seen, or makes the report.
    fn review_next(&mut self) {
        let at = self.review_seen.len();
        let total = self.game.moves.len();
        if at > total {
            let start = Position::from_fen(&self.game.start_fen).expect("the start position parsed once");
            self.review = Some(crate::play::review::report(&start, &self.game.moves, &self.review_seen));
            self.review_seen.clear();
            return;
        }
        let (pos, _) = self.position_at(at);
        if !pos.has_legal_moves() {
            // Mate or stalemate: nothing to search.
            self.review_seen.push(crate::play::review::Seen::ended(&pos));
            return self.review_next();
        }
        let limits = SearchLimits::depth(REVIEW_DEPTH);
        self.engine.think(&self.game.start_fen, &pos, &self.game.moves[..at], limits, MAX_LEVEL, self.seed);
        self.asked = Asked::Review(at);
    }

    /// Forgets a review: the game it was of has changed.
    fn drop_review(&mut self) {
        if self.reviewing() {
            self.engine.abort();
            self.asked = Asked::Nothing;
        }
        self.review = None;
        self.review_seen.clear();
    }

    /// The player's move, legal in the position on the board.
    pub fn play(&mut self, m: Move) {
        if !self.humans_turn() || !self.game.legal.contains(&m) {
            debug_assert!(false, "a move played out of turn or illegal");
            return;
        }
        if self.asked != Asked::Nothing && !matches!(self.asked, Asked::Move(_)) {
            self.engine.abort();
            self.asked = Asked::Nothing;
        }
        let mover = self.game.pos.side_to_move;
        self.game.play(m);
        self.clocks.on_move_played(mover);
        self.hint = None;
        self.redo.clear();
        self.declined = None;
    }

    /// Takes back the player's last move and the engine's answer to it — or, while the
    /// engine is thinking, the player's move it is thinking about.
    pub fn undo(&mut self) -> bool {
        if self.game.moves.is_empty() {
            return false;
        }
        self.drop_review();
        self.engine.abort();
        self.asked = Asked::Nothing;
        // Back until one of the player's moves is gone and it is the player's turn: the
        // engine is never left to move after a take-back, it would answer at once.
        let mut removed = Vec::new();
        let mut took_players = false;
        while let Some(&m) = self.game.moves.last() {
            let mover = !self.game.pos.side_to_move;
            self.game.take_back(1);
            removed.push(m);
            took_players |= mover == self.human;
            if took_players && self.game.pos.side_to_move == self.human {
                break;
            }
        }
        if !(took_players && self.game.pos.side_to_move == self.human) {
            // Only the engine's opening move was there: not the player's to take back.
            for &m in removed.iter().rev() {
                self.game.play(m);
            }
            return false;
        }
        self.redo.extend(removed);
        self.resigned = None;
        self.agreed = false;
        self.hint = None;
        true
    }

    /// Plays again what [`Session::undo`] took back, up to the player's next turn.
    pub fn redo(&mut self) -> bool {
        if self.redo.is_empty() || self.end().is_some() {
            return false;
        }
        self.drop_review();
        self.engine.abort();
        self.asked = Asked::Nothing;
        loop {
            let Some(m) = self.redo.pop() else { break };
            if !self.game.legal.contains(&m) {
                self.redo.clear();
                break;
            }
            self.game.play(m);
            if self.game.pos.side_to_move == self.human || self.end().is_some() {
                break;
            }
        }
        self.hint = None;
        true
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty() && self.end().is_none()
    }

    /// Asks the engine, at full strength and for at most a second, what it would play in
    /// the player's place.
    pub fn ask_hint(&mut self) {
        if !self.humans_turn() || self.hint.is_some() || self.hint_pending() {
            return;
        }
        self.engine.abort();
        let limits = SearchLimits::movetime(1000);
        self.engine.think(&self.game.start_fen, &self.game.pos, &self.game.moves, limits, MAX_LEVEL, self.seed);
        self.asked = Asked::Hint(self.game.moves.len());
    }

    /// The player offers a draw: Gaia takes it past the twentieth move when it does not
    /// think itself better.
    pub fn offer_draw(&mut self) -> bool {
        if self.end().is_some() {
            return false;
        }
        let accepted = self.game.pos.game_ply() >= 40 && self.engine_score.is_some_and(|s| s <= 30);
        if accepted {
            self.engine.abort();
            self.asked = Asked::Nothing;
            self.agreed = true;
        } else {
            self.declined = Some(Instant::now());
        }
        accepted
    }

    pub fn resign(&mut self) {
        if self.end().is_none() {
            self.engine.abort();
            self.asked = Asked::Nothing;
            self.resigned = Some(self.human);
        }
    }

    /// Plays on from an earlier position of the game: the moves after it are dropped.
    pub fn resume_from(&mut self, plies: usize) {
        if plies >= self.game.moves.len() {
            return;
        }
        self.drop_review();
        self.engine.abort();
        self.asked = Asked::Nothing;
        self.game.take_back(self.game.moves.len() - plies);
        self.redo.clear();
        self.resigned = None;
        self.agreed = false;
        self.hint = None;
        // The player takes the side to move, so that the game goes on from their turn.
        self.human = self.game.pos.side_to_move;
    }

    /// New engine options, for the searches to come.
    pub fn configure(&mut self, options: &EngineOptions) {
        self.ponder_enabled = options.ponder;
        self.engine.configure(options);
    }

    pub fn clear_hash(&mut self) {
        self.engine.clear_hash();
    }

    /// Nodes a second while the engine searches at full strength.
    pub fn nps(&self) -> Option<u32> {
        (self.level == MAX_LEVEL).then(|| self.engine.nps()).flatten()
    }

    /// The position after the first `plies` moves, with the last of them.
    pub fn position_at(&self, plies: usize) -> (Position, Option<Move>) {
        let mut pos = Position::from_fen(&self.game.start_fen).expect("the start position parsed once");
        let plies = plies.min(self.game.moves.len());
        for &m in &self.game.moves[..plies] {
            pos.make_move(m);
        }
        (pos, plies.checked_sub(1).map(|i| self.game.moves[i]))
    }

    /// The game as PGN.
    pub fn pgn(&self) -> String {
        let (white, black) = if self.human == Color::White {
            ("Player".to_string(), format!("GaiaChess level {}", self.level))
        } else {
            (format!("GaiaChess level {}", self.level), "Player".to_string())
        };
        let date = date_today();
        let result = match self.end() {
            Some(e) => match e.winner() {
                Some(Color::White) => "1-0",
                Some(Color::Black) => "0-1",
                None => "1/2-1/2",
            },
            None => "*",
        };
        san::to_pgn(
            &self.game,
            &[
                ("Event", "Casual game".into()),
                ("Site", "GaiaChess".into()),
                ("Date", date),
                ("Round", "-".into()),
                ("White", white),
                ("Black", black),
            ],
            result,
        )
    }
}

/// Today as PGN writes a date, from the system clock (UTC).
fn date_today() -> String {
    let days = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() / 86_400)
        .unwrap_or(0) as i64;
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}.{m:02}.{d:02}")
}

/// The king in check, if any.
pub fn check_square(pos: &Position) -> Option<usize> {
    pos.in_check().then(|| pos.king_sq(pos.side_to_move).0 as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_date_is_written_as_pgn_writes_it() {
        let d = date_today();
        assert_eq!(d.len(), 10);
        assert!(d.starts_with("20"));
    }

    #[test]
    fn a_game_kept_comes_back_as_it_was() {
        let mut s = Session::new(Setup {
            white: Some(true),
            level: 3,
            control: 1,
        });
        for text in ["e2e4", "e7e5", "g1f3"] {
            let m = crate::uci::parse_uci_move(&s.game.pos, text).unwrap();
            s.game.play(m);
        }
        let saved = s.saved();
        let back = Session::restore(&saved).unwrap();
        assert_eq!(back.game.moves, s.game.moves);
        assert_eq!(back.saved(), saved);
    }

    #[test]
    fn a_review_judges_every_move_and_finds_the_blunder() {
        let mut s = Session::new(Setup {
            white: Some(true),
            level: 1,
            control: 0,
        });
        // The fool's mate: 2.g4?? lets the queen in.
        for text in ["f2f3", "e7e5", "g2g4", "d8h4"] {
            let m = crate::uci::parse_uci_move(&s.game.pos, text).unwrap();
            s.game.play(m);
        }
        assert!(s.end().is_some());
        s.start_review();
        let start = Instant::now();
        while s.review.is_none() {
            assert!(start.elapsed().as_secs() < 60, "the review finishes");
            s.tick();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let r = s.review.as_ref().unwrap();
        assert_eq!(r.moves.len(), 4);
        assert_eq!(r.moves[2].judgment, Some(crate::play::review::Judgment::Blunder));
        assert!(r.moves[2].key);
        assert!(r.accuracy[1].unwrap() > r.accuracy[0].unwrap());
        // A take-back forgets it: it was of another game.
        assert!(s.undo());
        assert!(s.review.is_none());
    }

    #[test]
    fn a_weakened_gaia_takes_its_time_only_against_a_clock() {
        let thought = |s: &Session| Thought {
            best: s.game.legal[0],
            score: Some(20),
            ponder: None,
        };
        let mut timed = Session::new(Setup { white: Some(false), level: 8, control: 2 });
        // Into the middlegame, where a move is thought over.
        for text in ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "d2d3", "f8c5"] {
            let m = crate::uci::parse_uci_move(&timed.game.pos, text).unwrap();
            timed.game.play(m);
        }
        let ms: Vec<u64> = (0..20)
            .map(|i| {
                timed.seed = i;
                timed.think_ms(&thought(&timed))
            })
            .collect();
        assert!(ms.iter().all(|&t| t > 0), "{ms:?}");
        assert!(ms.iter().all(|&t| t < timed.clocks.remaining_ms(timed.game.pos.side_to_move)));
        let untimed = Session::new(Setup { white: Some(false), level: 8, control: 0 });
        assert_eq!(untimed.think_ms(&thought(&untimed)), 0);
        let full = Session::new(Setup { white: Some(false), level: MAX_LEVEL, control: 2 });
        assert_eq!(full.think_ms(&thought(&full)), 0);
    }

    #[test]
    fn a_take_back_returns_the_players_move_and_redo_plays_it_again() {
        let mut s = Session::new(Setup {
            white: Some(true),
            level: 1,
            control: 0,
        });
        for text in ["e2e4", "e7e5", "g1f3", "b8c6"] {
            let m = crate::uci::parse_uci_move(&s.game.pos, text).unwrap();
            s.game.play(m);
        }
        assert!(s.undo());
        assert_eq!(s.game.moves.len(), 2);
        assert_eq!(s.game.pos.side_to_move, Color::White);
        assert!(s.redo());
        assert_eq!(s.game.moves.len(), 4);
    }
}
