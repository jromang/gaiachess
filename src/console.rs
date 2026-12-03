//! The console interface (feature `console`): a game against Gaia in a terminal. The
//! board in Unicode with ANSI colours (plain letters when the output is not a terminal
//! or `NO_COLOR` is set), moves typed in algebraic notation or coordinates, and a few
//! words for the rest — the same game, levels and book as the windows.

use std::io::{BufRead, IsTerminal, Write};
use std::time::Duration;

use crate::play::engine::MAX_LEVEL;
use crate::play::game::GameState;
use crate::play::san;
use crate::play::session::{End, Session, Setup};
use crate::position::Position;
use crate::types::{Color, Move, Piece, PieceType};

const HELP: &str = "\
Moves: e4, Nf3, O-O, exd5, e8=Q (or coordinates: e2e4, e7e8q)
  new [white|black|random] [N]   a new game, at level N (1 to 20)
  level N      Gaia's level from now on
  undo, redo   take back your last move, or play it again
  hint         what Gaia would play in your place
  flip         turn the board round
  moves        the game so far        fen, pgn   the position, the game
  draw         offer a draw           resign     give up the game
  help         this list              quit       leave";

struct Console {
    session: Session,
    flipped: bool,
    colour: bool,
}

fn glyph(piece: Piece, unicode: bool) -> char {
    if !unicode {
        return piece.to_char();
    }
    // The filled glyphs for both sides: the colour of the ink tells them apart, and they
    // read better than the outlined ones on a coloured square.
    match piece.piece_type() {
        PieceType::Pawn => '♟',
        PieceType::Knight => '♞',
        PieceType::Bishop => '♝',
        PieceType::Rook => '♜',
        PieceType::Queen => '♛',
        PieceType::King => '♚',
    }
}

impl Console {
    fn board(&self, pos: &Position, last: Option<Move>) -> String {
        let mut out = String::new();
        let marked = last.map(|m| (m.from_sq().0 as usize, m.lands_on().0 as usize));
        let check = pos
            .in_check()
            .then(|| pos.king_sq(pos.side_to_move).0 as usize);
        for row in 0..8 {
            let rank = if self.flipped { row } else { 7 - row };
            out.push_str(&format!(" {} ", rank + 1));
            for col in 0..8 {
                let file = if self.flipped { 7 - col } else { col };
                let square = rank * 8 + file;
                let piece = pos.board[square];
                let light = (file + rank) % 2 == 1;
                if self.colour {
                    let bg = if check == Some(square) {
                        "48;5;167"
                    } else if marked.is_some_and(|(a, b)| a == square || b == square) {
                        if light { "48;5;186" } else { "48;5;143" }
                    } else if light {
                        "48;5;180"
                    } else {
                        "48;5;137"
                    };
                    let (fg, ch) = if piece == Piece::NONE {
                        ("39", ' ')
                    } else if piece.color() == Color::White {
                        ("97;1", glyph(piece, true))
                    } else {
                        ("30", glyph(piece, true))
                    };
                    out.push_str(&format!("\x1b[{bg};{fg}m {ch} \x1b[0m"));
                } else {
                    let ch = if piece == Piece::NONE {
                        if light { '.' } else { ':' }
                    } else {
                        glyph(piece, false)
                    };
                    out.push_str(&format!(" {ch}"));
                }
            }
            out.push('\n');
        }
        let files: Vec<String> = (0..8)
            .map(|c| {
                let f = if self.flipped { 7 - c } else { c };
                let letter = (b'a' + f as u8) as char;
                if self.colour {
                    format!(" {letter} ")
                } else {
                    format!(" {letter}")
                }
            })
            .collect();
        out.push_str(&format!("   {}\n", files.concat()));
        out
    }

    /// A move as this terminal writes it: piece symbols where Unicode is drawn.
    fn notation(&self, san: &str, white: bool) -> String {
        if self.colour {
            san::figurine(san, white)
        } else {
            san.to_string()
        }
    }

    fn show(&self) {
        let game = &self.session.game;
        println!();
        print!("{}", self.board(&game.pos, game.moves.last().copied()));
        let level = self.session.level;
        let rating = crate::skill::rating_for(i32::from(level));
        let strength = if rating.elo > 0 {
            format!("level {level}, about {} Elo ({})", rating.elo, rating.player)
        } else {
            format!("level {level} ({})", rating.player)
        };
        let sans = san::san_list(game);
        if let Some(last) = sans.last() {
            let n = game.moves.len();
            let start = Position::from_fen(&game.start_fen).map(|p| p.game_ply()).unwrap_or(0) as usize;
            let ply = start + n - 1;
            let dots = if ply % 2 == 0 { "." } else { "..." };
            let last = self.notation(last, ply % 2 == 0);
            println!("   Last move: {}{dots} {last}    Gaia: {strength}", ply / 2 + 1);
        } else {
            println!("   Gaia: {strength}");
        }
    }

    fn result(&self, end: End) -> String {
        let how = match end {
            End::Checkmate(_) => "checkmate",
            End::Stalemate => "stalemate",
            End::Rule => "repetition, the fifty-move rule or too little material",
            End::Flag(_) => "time",
            End::Resigned(_) => "resignation",
            End::Agreed => "agreement",
        };
        match end.winner() {
            Some(c) if c == self.session.human => format!("You win by {how}."),
            Some(_) => format!("Gaia wins by {how}."),
            None => format!("Draw by {how}."),
        }
    }

    /// Lets the engine play until it is the player's turn or the game is over.
    fn engine_turn(&mut self) {
        let mut said = false;
        while self.session.end().is_none() && !self.session.humans_turn() {
            if !said {
                print!("   Gaia is thinking…");
                let _ = std::io::stdout().flush();
                said = true;
            }
            let before = self.session.game.moves.len();
            self.session.tick();
            if self.session.game.moves.len() != before {
                // The move in notation, from the position before it.
                let m = *self.session.game.moves.last().expect("a move was played");
                let (pos, _) = self.session.position_at(before);
                let white = pos.side_to_move == Color::White;
                println!("\r   Gaia plays {}          ", self.notation(&san::to_san(&pos, m), white));
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// Handles a line typed by the player. False to leave.
    fn command(&mut self, line: &str) -> bool {
        let words: Vec<&str> = line.split_whitespace().collect();
        let Some(&first) = words.first() else {
            return true;
        };
        match first.to_ascii_lowercase().as_str() {
            "quit" | "exit" | "q" => return false,
            "help" | "?" | "h" => println!("{HELP}"),
            "flip" => {
                self.flipped = !self.flipped;
                self.show();
            }
            "new" => {
                let mut setup = self.session.setup();
                for w in &words[1..] {
                    match w.to_ascii_lowercase().as_str() {
                        "white" | "w" => setup.white = Some(true),
                        "black" | "b" => setup.white = Some(false),
                        "random" | "r" => setup.white = None,
                        n => {
                            if let Ok(level) = n.parse::<u8>() {
                                setup.level = level.clamp(1, MAX_LEVEL);
                            }
                        }
                    }
                }
                self.session = Session::new(setup);
                self.flipped = self.session.human == Color::Black;
                self.show();
            }
            "level" => match words.get(1).and_then(|w| w.parse::<u8>().ok()) {
                Some(level) => {
                    let mut setup = self.session.setup();
                    setup.level = level.clamp(1, MAX_LEVEL);
                    let game = GameState::from_fen(&self.session.game.start_fen)
                        .map(|mut g| {
                            for &m in &self.session.game.moves {
                                g.play(m);
                            }
                            g
                        })
                        .expect("the game replays");
                    self.session = Session::from_game(game, setup);
                    println!("   Gaia now plays at level {}.", setup.level);
                }
                None => println!("   level N, from 1 to {MAX_LEVEL}"),
            },
            "undo" => {
                if self.session.undo() {
                    self.show();
                } else {
                    println!("   Nothing to take back.");
                }
            }
            "redo" => {
                if self.session.redo() {
                    self.show();
                } else {
                    println!("   Nothing to play again.");
                }
            }
            "hint" => {
                self.session.ask_hint();
                while self.session.hint_pending() {
                    self.session.tick();
                    std::thread::sleep(Duration::from_millis(10));
                }
                match self.session.hint {
                    Some(m) => {
                        let pos = &self.session.game.pos;
                        let white = pos.side_to_move == Color::White;
                        println!("   Try {}.", self.notation(&san::to_san(pos, m), white));
                    }
                    None => println!("   No hint now."),
                }
            }
            "moves" => {
                let sans = san::san_list(&self.session.game);
                let mut line = String::new();
                for (i, s) in sans.iter().enumerate() {
                    if i % 2 == 0 {
                        line.push_str(&format!("{}. ", i / 2 + 1));
                    }
                    line.push_str(&self.notation(s, i % 2 == 0));
                    line.push(' ');
                }
                println!("   {}", line.trim_end());
            }
            "fen" => println!("   {}", self.session.game.pos.to_fen()),
            "pgn" => print!("{}", self.session.pgn()),
            "draw" => {
                if self.session.offer_draw() {
                    println!("   Gaia accepts the draw.");
                } else {
                    println!("   Gaia declines the draw.");
                }
            }
            "resign" => self.session.resign(),
            _ => {
                if self.session.end().is_some() {
                    println!("   The game is over: new, undo or quit.");
                } else if !self.session.humans_turn() {
                    println!("   Not your turn.");
                } else {
                    match san::parse(&self.session.game.pos, first) {
                        Some(m) => {
                            self.session.play(m);
                            self.engine_turn();
                            self.show();
                        }
                        None => println!("   \"{first}\" is not a legal move here (help lists the commands)."),
                    }
                }
            }
        }
        if let Some(end) = self.session.end() {
            println!("   {}", self.result(end));
        }
        true
    }
}

/// Plays a game in the terminal until the player leaves. `lines`: stdin already being
/// read by someone else (the launch probe), else it is read here.
pub fn run(level: u8, black: bool, lines: Option<std::sync::mpsc::Receiver<String>>) {
    let colour = std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none();
    let setup = Setup {
        white: Some(!black),
        level: if (1..=MAX_LEVEL).contains(&level) { level } else { MAX_LEVEL },
        control: 0,
    };
    let mut c = Console {
        session: Session::new(setup),
        flipped: black,
        colour,
    };
    println!("GaiaChess {} — type a move, or help.", env!("CARGO_PKG_VERSION"));
    c.engine_turn();
    c.show();
    let mut lines: Box<dyn Iterator<Item = String>> = match lines {
        Some(rx) => Box::new(rx.into_iter()),
        None => Box::new(std::io::stdin().lock().lines().map_while(Result::ok)),
    };
    loop {
        print!("> ");
        let _ = std::io::stdout().flush();
        let Some(line) = lines.next() else { break };
        if !c.command(line.trim()) {
            break;
        }
        // A move taken back past the engine's, or a new game with Black: its turn.
        if c.session.end().is_none() && !c.session.humans_turn() {
            c.engine_turn();
            c.show();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_plain_board_reads_as_a_diagram() {
        let c = Console {
            session: Session::new(Setup::default()),
            flipped: false,
            colour: false,
        };
        let text = c.board(&c.session.game.pos, None);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 9);
        assert!(lines[0].starts_with(" 8  r n b q k b n r"), "{}", lines[0]);
        assert!(lines[7].starts_with(" 1  R N B Q K B N R"), "{}", lines[7]);
        assert!(lines[8].contains("a b c d e f g h"));
    }
}
