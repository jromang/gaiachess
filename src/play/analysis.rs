//! Analysis: the engine's best lines, several at once, while it searches.
//!
//! The analysing engine is a second GaiaChess, this very program started with `--no-gui`
//! and spoken to in UCI, as a chess interface would. It gets the whole thread pool, the
//! `MultiPV` and `Threads` options, the displayed score scale, and none of the game
//! engine's state: the two never share a stop flag or a hash table. The network's weights
//! are shared between the processes already.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

/// A score from the point of view of the side to move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Score {
    /// Centipawns on the displayed, pawn-anchored scale.
    Cp(i32),
    /// Mate in that many moves; negative when the side to move is mated.
    Mate(i32),
}

/// One line of the analysis.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Line {
    pub depth: i32,
    pub score: Score,
    /// Win, draw and loss in per mille for the side to move, when asked for.
    pub wdl: Option<[u16; 3]>,
    /// The moves, in coordinates.
    pub pv: Vec<String>,
}

/// What the analysis has found so far.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Snapshot {
    /// The depth of the first line.
    pub depth: i32,
    pub nps: u64,
    /// The best line first.
    pub lines: Vec<Line>,
    /// The search has ended by itself: a position with no move, or one solved.
    pub done: bool,
}

/// One `info` line with a principal variation, as the engine prints it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Info {
    pub multipv: usize,
    pub depth: i32,
    pub score: Score,
    pub wdl: Option<[u16; 3]>,
    pub nps: u64,
    pub pv: Vec<String>,
}

/// Reads an `info` line; `None` for one without a principal variation, or for a bound
/// (an aspiration window's fail high or low, which the exact line soon replaces).
pub fn parse_info(line: &str) -> Option<Info> {
    let mut words = line.split_whitespace();
    if words.next()? != "info" {
        return None;
    }
    let (mut multipv, mut depth, mut score, mut nps, mut pv) = (1usize, None, None, 0u64, Vec::new());
    let mut wdl = None;
    while let Some(word) = words.next() {
        match word {
            "depth" => depth = words.next()?.parse().ok(),
            "multipv" => multipv = words.next()?.parse().ok()?,
            "nps" => nps = words.next()?.parse().unwrap_or(0),
            "score" => {
                let kind = words.next()?;
                let value: i32 = words.next()?.parse().ok()?;
                score = Some(match kind {
                    "mate" => Score::Mate(value),
                    _ => Score::Cp(value),
                });
            }
            "lowerbound" | "upperbound" => return None,
            "wdl" => {
                let mut next = || words.next().and_then(|w| w.parse::<u16>().ok());
                wdl = Some([next()?, next()?, next()?]);
            }
            "pv" => {
                pv = words.by_ref().map(str::to_string).collect();
                break;
            }
            _ => {}
        }
    }
    if pv.is_empty() || multipv == 0 {
        return None;
    }
    Some(Info {
        multipv,
        depth: depth?,
        score: score?,
        wdl,
        nps,
        pv,
    })
}

#[derive(Default)]
struct Shared {
    /// Searches asked for, and `bestmove`s heard: the lines heard while the two differ by
    /// one belong to the search under way, the others to one already given up.
    started: u64,
    finished: u64,
    snapshot: Snapshot,
}

pub struct Analyzer {
    child: Child,
    stdin: ChildStdin,
    shared: Arc<Mutex<Shared>>,
    reader: Option<JoinHandle<()>>,
    /// The position last asked about, to ask again after a change of option.
    position: String,
    options: crate::play::uci_engine::EngineOptions,
    lines: usize,
    wdl: bool,
}

/// Threads an analysis gets unless told otherwise: every one the machine has.
pub fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

impl Analyzer {
    /// Starts the analysing engine; it waits for a position.
    pub fn spawn(options: &crate::play::uci_engine::EngineOptions, lines: usize, wdl: bool) -> std::io::Result<Analyzer> {
        let exe = std::env::current_exe()?;
        let mut child = Command::new(exe)
            .arg("--no-gui")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        let stdin = child.stdin.take().expect("piped");
        let stdout = child.stdout.take().expect("piped");
        let shared = Arc::new(Mutex::new(Shared::default()));
        let heard = Arc::clone(&shared);
        let reader = std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                let mut s = heard.lock().expect("the analysis state is never poisoned");
                if line.starts_with("bestmove") {
                    s.finished += 1;
                    if s.finished == s.started {
                        s.snapshot.done = true;
                    }
                    continue;
                }
                if s.finished + 1 != s.started {
                    continue;
                }
                if let Some(info) = parse_info(&line) {
                    let i = info.multipv - 1;
                    let lines = &mut s.snapshot.lines;
                    if lines.len() <= i {
                        lines.resize(i + 1, Line { depth: 0, score: Score::Cp(0), wdl: None, pv: Vec::new() });
                    }
                    lines[i] = Line {
                        depth: info.depth,
                        score: info.score,
                        wdl: info.wdl,
                        pv: info.pv,
                    };
                    if i == 0 {
                        s.snapshot.depth = info.depth;
                    }
                    if info.nps > 0 {
                        s.snapshot.nps = info.nps;
                    }
                }
            }
        });
        let mut a = Analyzer {
            child,
            stdin,
            shared,
            reader: Some(reader),
            position: String::new(),
            options: options.clone(),
            lines: lines.clamp(1, 5),
            wdl,
        };
        a.send("uci");
        a.send("setoption name NormalizeScore value true");
        a.send_options();
        Ok(a)
    }

    fn send(&mut self, line: &str) {
        // A dead engine shows as lines that stop coming; nothing more to do here.
        let _ = writeln!(self.stdin, "{line}");
        let _ = self.stdin.flush();
    }

    fn send_options(&mut self) {
        // Pondering means nothing to an analysis, which never answers a move.
        let options = crate::play::uci_engine::EngineOptions {
            ponder: false,
            ..self.options.clone()
        };
        for line in options.commands() {
            self.send(&line);
        }
        let (lines, wdl) = (self.lines, self.wdl);
        self.send(&format!("setoption name MultiPV value {lines}"));
        self.send(&format!("setoption name UCI_ShowWDL value {wdl}"));
    }

    /// Analyses the position reached by `moves` (in coordinates) from `start_fen`, until
    /// told otherwise; whatever was being analysed is given up.
    pub fn analyse(&mut self, start_fen: &str, moves: &[String]) {
        let position = if moves.is_empty() {
            format!("position fen {start_fen}")
        } else {
            format!("position fen {start_fen} moves {}", moves.join(" "))
        };
        self.position = position;
        self.restart();
    }

    fn restart(&mut self) {
        self.send("stop");
        {
            let mut s = self.shared.lock().expect("the analysis state is never poisoned");
            s.started += 1;
            s.snapshot = Snapshot::default();
        }
        let position = self.position.clone();
        self.send(&position);
        self.send("go infinite");
    }

    /// Changes the options and the lines, and starts the position again with them.
    pub fn set_options(&mut self, options: &crate::play::uci_engine::EngineOptions, lines: usize, wdl: bool) {
        let lines = lines.clamp(1, 5);
        if *options == self.options && lines == self.lines && wdl == self.wdl {
            return;
        }
        self.options = options.clone();
        self.lines = lines;
        self.wdl = wdl;
        self.send("stop");
        self.send_options();
        if !self.position.is_empty() {
            self.restart();
        }
    }

    pub fn clear_hash(&mut self) {
        self.send("stop");
        self.send("setoption name Clear Hash");
        if !self.position.is_empty() {
            self.restart();
        }
    }

    pub fn snapshot(&self) -> Snapshot {
        self.shared.lock().expect("the analysis state is never poisoned").snapshot.clone()
    }
}

impl Drop for Analyzer {
    fn drop(&mut self) {
        self.send("stop");
        self.send("quit");
        // The engine leaves at once on `quit`; one that does not is not waited for.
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
    fn an_info_line_is_read_and_a_bound_is_not() {
        let line = "info depth 18 seldepth 25 multipv 2 score cp -34 nodes 1000 nps 2000000 hashfull 3 tbhits 0 time 50 pv e7e5 g1f3 b8c6";
        let info = parse_info(line).unwrap();
        assert_eq!(info.multipv, 2);
        assert_eq!(info.depth, 18);
        assert_eq!(info.score, Score::Cp(-34));
        assert_eq!(info.nps, 2_000_000);
        assert_eq!(info.pv, ["e7e5", "g1f3", "b8c6"]);
        let wdl = parse_info("info depth 9 multipv 1 score cp 20 wdl 450 400 150 nodes 5 pv e2e4").unwrap();
        assert_eq!(wdl.wdl, Some([450, 400, 150]));
        let mate = parse_info("info depth 9 multipv 1 score mate -3 nodes 5 pv h7h6").unwrap();
        assert_eq!(mate.score, Score::Mate(-3));
        assert!(parse_info("info depth 9 multipv 1 score cp 20 lowerbound nodes 5 pv e2e4").is_none());
        assert!(parse_info("info string NNUE network: shared").is_none());
        assert!(parse_info("bestmove e2e4").is_none());
    }
}
