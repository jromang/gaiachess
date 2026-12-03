//! The game engine as a chess interface sees it: this very program started with
//! `--no-gui` and spoken to in UCI.
//!
//! The studio plays through this rather than through the engine kept in its own process,
//! so that every option a player can set — memory, threads, pondering, tablebases — is
//! the engine's own UCI option, applied exactly as in a match. The level is `Skill Level`
//! and `Skill Seed`; scores come in the engine's own units (`NormalizeScore false`), which
//! the draw offer and the review weigh.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use crate::play::engine::Thought;
use crate::position::Position;
use crate::timeman::SearchLimits;
use crate::types::{Move, SCORE_MATE};

/// The options a player sets for the engine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineOptions {
    pub hash_mb: usize,
    pub threads: usize,
    pub ponder: bool,
    /// Folders of tablebases; empty: none.
    pub syzygy: String,
    pub nalimov: String,
    pub online_tb: bool,
}

impl EngineOptions {
    /// The `setoption` lines that set these options.
    pub fn commands(&self) -> Vec<String> {
        let mut out = vec![
            format!("setoption name Hash value {}", self.hash_mb.max(1)),
            format!("setoption name Threads value {}", self.threads.max(1)),
            format!("setoption name Ponder value {}", self.ponder),
            format!("setoption name OnlineTB value {}", self.online_tb),
        ];
        // An empty path is sent as `<empty>`, which UCI engines read as none.
        let path = |p: &str| if p.trim().is_empty() { "<empty>".to_string() } else { p.trim().to_string() };
        out.push(format!("setoption name SyzygyPath value {}", path(&self.syzygy)));
        out.push(format!("setoption name NalimovPath value {}", path(&self.nalimov)));
        out
    }
}

/// What the game needs of an engine, whichever kind it is.
pub trait GameEngine: Send {
    fn new_game(&mut self);
    /// Asks for a move in the position reached by `moves` from `start_fen` (which is
    /// `pos`); any search under way is given up.
    fn think(&mut self, start_fen: &str, pos: &Position, moves: &[Move], limits: SearchLimits, level: u8, seed: u64);
    /// Thinks on the player's time about the position it expects next.
    fn ponder(&mut self, start_fen: &str, pos: &Position, moves: &[Move], limits: SearchLimits, level: u8, seed: u64);
    /// Turns a ponder on `pos` into the real search; false if it was about another one.
    fn ponderhit(&mut self, pos: &Position) -> bool;
    fn abort(&mut self);
    fn poll(&mut self) -> Option<Thought>;
    fn tick(&mut self) {}
    fn nps(&self) -> Option<u32>;
    /// New options, for the searches to come.
    fn configure(&mut self, _options: &EngineOptions) {}
    /// Empties the hash table.
    fn clear_hash(&mut self) {}
}

impl GameEngine for crate::play::engine::Engine {
    fn new_game(&mut self) {
        crate::play::engine::Engine::new_game(self);
    }
    fn think(&mut self, _start: &str, pos: &Position, moves: &[Move], limits: SearchLimits, level: u8, seed: u64) {
        crate::play::engine::Engine::think(self, pos, moves, limits, level, seed);
    }
    fn ponder(&mut self, _start: &str, pos: &Position, moves: &[Move], limits: SearchLimits, level: u8, seed: u64) {
        crate::play::engine::Engine::ponder(self, pos, moves, limits, level, seed);
    }
    fn ponderhit(&mut self, pos: &Position) -> bool {
        crate::play::engine::Engine::ponderhit(self, pos)
    }
    fn abort(&mut self) {
        crate::play::engine::Engine::abort(self);
    }
    fn poll(&mut self) -> Option<Thought> {
        crate::play::engine::Engine::poll(self)
    }
    fn tick(&mut self) {
        crate::play::engine::Engine::tick(self);
    }
    fn nps(&self) -> Option<u32> {
        crate::play::engine::Engine::nps(self)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Busy {
    Idle,
    Searching,
    Pondering,
}

/// A `bestmove` heard, with the last score of its search.
struct Answer {
    best: String,
    ponder: Option<String>,
    score: Option<i32>,
}

#[derive(Default)]
struct Heard {
    /// `bestmove`s heard so far, numbering the answers.
    received: u64,
    answers: VecDeque<(u64, Answer)>,
    /// The last score and speed of the search under way.
    score: Option<i32>,
    nps: Option<u32>,
}

pub struct UciEngine {
    child: Child,
    stdin: ChildStdin,
    heard: Arc<Mutex<Heard>>,
    reader: Option<JoinHandle<()>>,
    /// Searches sent, and the one whose answer is wanted with the position it was about.
    sent: u64,
    wanted: Option<(u64, Box<Position>)>,
    busy: Busy,
    pondered: u64,
    options: EngineOptions,
    skill: Option<(u8, u64)>,
}

/// A score from `info`, in the engine's own units: centipawns as they are (the engine
/// was told not to normalise them), a mate as the search writes one.
fn internal(kind: &str, value: i32) -> i32 {
    match kind {
        "mate" if value > 0 => SCORE_MATE - (2 * value - 1),
        "mate" => -(SCORE_MATE - 2 * value.abs()),
        _ => value,
    }
}

impl UciEngine {
    pub fn spawn(options: &EngineOptions) -> std::io::Result<UciEngine> {
        let exe = std::env::current_exe()?;
        let mut child = Command::new(exe)
            .arg("--no-gui")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        let stdin = child.stdin.take().expect("piped");
        let stdout = child.stdout.take().expect("piped");
        let heard = Arc::new(Mutex::new(Heard::default()));
        let shared = Arc::clone(&heard);
        let reader = std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                let mut h = shared.lock().expect("the engine state is never poisoned");
                let mut words = line.split_whitespace();
                match words.next() {
                    Some("info") => {
                        let mut bound = false;
                        let mut score = None;
                        while let Some(w) = words.next() {
                            match w {
                                "score" => {
                                    let kind = words.next().unwrap_or("cp");
                                    score = words.next().and_then(|v| v.parse().ok()).map(|v| internal(kind, v));
                                }
                                "lowerbound" | "upperbound" => bound = true,
                                "nps" => h.nps = words.next().and_then(|v| v.parse().ok()),
                                "pv" => break,
                                _ => {}
                            }
                        }
                        if let (Some(s), false) = (score, bound) {
                            h.score = Some(s);
                        }
                    }
                    Some("bestmove") => {
                        let best = words.next().unwrap_or("0000").to_string();
                        let ponder = match (words.next(), words.next()) {
                            (Some("ponder"), Some(p)) => Some(p.to_string()),
                            _ => None,
                        };
                        h.received += 1;
                        let id = h.received;
                        let score = h.score.take();
                        h.answers.push_back((id, Answer { best, ponder, score }));
                        h.nps = None;
                    }
                    _ => {}
                }
            }
        });
        let mut e = UciEngine {
            child,
            stdin,
            heard,
            reader: Some(reader),
            sent: 0,
            wanted: None,
            busy: Busy::Idle,
            pondered: 0,
            options: options.clone(),
            skill: None,
        };
        e.send("uci");
        e.send("setoption name NormalizeScore value false");
        for line in options.commands() {
            e.send(&line);
        }
        e.send("isready");
        Ok(e)
    }

    fn send(&mut self, line: &str) {
        let _ = writeln!(self.stdin, "{line}");
        let _ = self.stdin.flush();
    }

    fn go(&mut self, start_fen: &str, pos: &Position, moves: &[Move], limits: &SearchLimits, level: u8, seed: u64, ponder: bool) {
        self.abort();
        if self.skill != Some((level, seed)) {
            self.send(&format!("setoption name Skill Level value {level}"));
            self.send(&format!("setoption name Skill Seed value {}", seed % 1_000_000_000));
            self.skill = Some((level, seed));
        }
        let mut position = format!("position fen {start_fen}");
        if !moves.is_empty() {
            position.push_str(" moves");
            for m in moves {
                position.push(' ');
                position.push_str(&m.to_uci());
            }
        }
        self.send(&position);
        let mut go = String::from("go");
        if ponder {
            go.push_str(" ponder");
        }
        if limits.infinite {
            go.push_str(" infinite");
        } else if let Some(d) = limits.depth {
            go.push_str(&format!(" depth {d}"));
        } else if let Some(t) = limits.movetime {
            go.push_str(&format!(" movetime {t}"));
        } else if let Some(t) = limits.time {
            // Both clocks as the side to move's: the engine reads its own.
            let inc = limits.inc;
            go.push_str(&format!(" wtime {t} btime {t} winc {inc} binc {inc}"));
        }
        self.send(&go);
        self.sent += 1;
        self.wanted = Some((self.sent, Box::new(pos.clone())));
        self.busy = if ponder { Busy::Pondering } else { Busy::Searching };
    }
}

impl GameEngine for UciEngine {
    fn new_game(&mut self) {
        self.abort();
        self.send("ucinewgame");
    }

    fn think(&mut self, start: &str, pos: &Position, moves: &[Move], limits: SearchLimits, level: u8, seed: u64) {
        self.go(start, pos, moves, &limits, level, seed, false);
    }

    fn ponder(&mut self, start: &str, pos: &Position, moves: &[Move], limits: SearchLimits, level: u8, seed: u64) {
        self.go(start, pos, moves, &limits, level, seed, true);
        self.pondered = pos.key;
    }

    fn ponderhit(&mut self, pos: &Position) -> bool {
        if self.busy != Busy::Pondering || self.pondered != pos.key {
            return false;
        }
        self.send("ponderhit");
        self.busy = Busy::Searching;
        true
    }

    fn abort(&mut self) {
        if self.busy != Busy::Idle {
            self.send("stop");
            self.busy = Busy::Idle;
        }
        self.wanted = None;
    }

    fn poll(&mut self) -> Option<Thought> {
        if self.busy == Busy::Pondering {
            return None;
        }
        let (id, pos) = self.wanted.as_ref()?;
        let mut h = self.heard.lock().expect("the engine state is never poisoned");
        while h.answers.front().is_some_and(|(n, _)| n < id) {
            h.answers.pop_front();
        }
        let (n, answer) = h.answers.front()?;
        if n != id {
            return None;
        }
        let best = crate::uci::parse_uci_move(pos, &answer.best).unwrap_or(Move::NONE);
        let ponder = answer.ponder.as_deref().and_then(|p| {
            let mut after = (**pos).clone();
            (best != Move::NONE).then(|| after.make_move(best))?;
            crate::uci::parse_uci_move(&after, p)
        });
        let thought = Thought {
            best,
            score: answer.score,
            ponder,
        };
        h.answers.pop_front();
        drop(h);
        self.wanted = None;
        self.busy = Busy::Idle;
        Some(thought)
    }

    fn nps(&self) -> Option<u32> {
        if self.busy == Busy::Idle {
            return None;
        }
        self.heard.lock().ok()?.nps
    }

    fn configure(&mut self, options: &EngineOptions) {
        if *options == self.options {
            return;
        }
        // Carried out by the engine once its search is over, as UCI requires.
        for line in options.commands() {
            self.send(&line);
        }
        self.options = options.clone();
    }

    fn clear_hash(&mut self) {
        self.send("setoption name Clear Hash");
    }
}

impl Drop for UciEngine {
    fn drop(&mut self) {
        self.send("stop");
        self.send("quit");
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(500);
        while std::time::Instant::now() < deadline {
            if let Ok(Some(_)) = self.child.try_wait() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mates_come_back_in_the_engines_units() {
        assert_eq!(internal("cp", 57), 57);
        assert_eq!(internal("mate", 1), SCORE_MATE - 1);
        assert_eq!(internal("mate", -2), -(SCORE_MATE - 4));
        assert!(crate::types::is_mate_score(internal("mate", 3)));
    }

    #[test]
    fn the_options_are_sent_as_setoption_lines() {
        let o = EngineOptions {
            hash_mb: 256,
            threads: 8,
            ponder: true,
            syzygy: String::new(),
            nalimov: "/tb/nalimov".into(),
            online_tb: false,
        };
        let lines = o.commands();
        assert!(lines.contains(&"setoption name Hash value 256".to_string()));
        assert!(lines.contains(&"setoption name SyzygyPath value <empty>".to_string()));
        assert!(lines.contains(&"setoption name NalimovPath value /tb/nalimov".to_string()));
    }
}
