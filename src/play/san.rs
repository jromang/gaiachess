//! Standard algebraic notation, written and read, and the PGN of a game.
//!
//! Reading matches what was typed against the notation of every legal move, so that
//! what is accepted is exactly what is written, with the usual slack: check and
//! annotation marks are optional, castling may be written with zeros, and coordinates
//! (`e2e4`, `e7e8q`) are understood too.

use crate::movegen;
use crate::position::Position;
use crate::types::{ArrayBuf, MAX_MOVES, MT_CASTLING, MT_EN_PASSANT, MT_PROMOTION, Move, Piece, PieceType};

use super::game::{GameState, Outcome, STARTPOS};

fn legal_moves(pos: &Position) -> Vec<Move> {
    let mut buf = ArrayBuf::<Move, MAX_MOVES>::new();
    let count = movegen::generate_legal_moves(pos, &mut buf);
    (0..count).map(|i| buf[i]).collect()
}

/// The letter of a piece in English notation; none for a pawn.
pub fn letter(pt: PieceType) -> &'static str {
    match pt {
        PieceType::Pawn => "",
        PieceType::Knight => "N",
        PieceType::Bishop => "B",
        PieceType::Rook => "R",
        PieceType::Queen => "Q",
        PieceType::King => "K",
    }
}

/// `m`, legal in `pos`, in standard algebraic notation, with its `+` or `#`.
pub fn to_san(pos: &Position, m: Move) -> String {
    let mut s = san_without_check(pos, m);
    let mut after = pos.clone();
    after.make_move(m);
    if after.in_check() {
        s.push(if after.has_legal_moves() { '+' } else { '#' });
    }
    s
}

fn san_without_check(pos: &Position, m: Move) -> String {
    let from = m.from_sq();
    if m.move_type() == MT_CASTLING {
        return if m.to_sq().file() > from.file() { "O-O" } else { "O-O-O" }.to_string();
    }
    let to = m.to_sq();
    let piece = pos.piece_on(from);
    debug_assert!(piece != Piece::NONE, "a move starts from a piece");
    let pt = piece.piece_type();
    let capture = pos.piece_on(to) != Piece::NONE || m.move_type() == MT_EN_PASSANT;
    let mut s = String::with_capacity(8);
    if pt == PieceType::Pawn {
        if capture {
            s.push((b'a' + from.file()) as char);
        }
    } else {
        s.push_str(letter(pt));
        // Another piece of the kind that can go there too: the file if it tells them
        // apart, else the rank, else both.
        let rivals: Vec<Move> = legal_moves(pos)
            .into_iter()
            .filter(|o| {
                *o != m
                    && o.to_sq() == to
                    && o.move_type() != MT_CASTLING
                    && pos.piece_on(o.from_sq()) == piece
            })
            .collect();
        if !rivals.is_empty() {
            let same_file = rivals.iter().any(|o| o.from_sq().file() == from.file());
            let same_rank = rivals.iter().any(|o| o.from_sq().rank() == from.rank());
            if !same_file {
                s.push((b'a' + from.file()) as char);
            } else if !same_rank {
                s.push((b'1' + from.rank()) as char);
            } else {
                s.push_str(&from.to_string());
            }
        }
    }
    if capture {
        s.push('x');
    }
    s.push_str(&to.to_string());
    if m.move_type() == MT_PROMOTION {
        s.push('=');
        s.push_str(letter(m.promo_type()));
    }
    s
}

/// A move in figurine notation: the piece's letter, and a promotion's, written as the
/// piece's symbol (`♘f3`, `e8=♕`), outlined for White and filled for Black.
pub fn figurine(san: &str, white: bool) -> String {
    let symbol = |c: char| -> Option<char> {
        let (w, b) = match c {
            'K' => ('♔', '♚'),
            'Q' => ('♕', '♛'),
            'R' => ('♖', '♜'),
            'B' => ('♗', '♝'),
            'N' => ('♘', '♞'),
            _ => return None,
        };
        Some(if white { w } else { b })
    };
    let mut out = String::with_capacity(san.len() + 4);
    for (i, c) in san.chars().enumerate() {
        // Only the first character and the one after `=` are pieces: `Bxb5` and `bxc6`
        // differ by case, and a square's file never is upper case.
        let piece_place = i == 0 || out.ends_with('=');
        match symbol(c).filter(|_| piece_place) {
            Some(sym) => out.push(sym),
            None => out.push(c),
        }
    }
    out
}

/// A move in algebraic notation cut where its pieces are: the piece that moves, what
/// is between, the piece a pawn becomes, its check mark. For drawing the pieces as
/// pictures.
pub fn pieces_in(san: &str) -> (Option<PieceType>, &str, Option<PieceType>, &str) {
    let kind = |c: char| match c {
        'K' => Some(PieceType::King),
        'Q' => Some(PieceType::Queen),
        'R' => Some(PieceType::Rook),
        'B' => Some(PieceType::Bishop),
        'N' => Some(PieceType::Knight),
        _ => None,
    };
    let (lead, rest) = match san.chars().next().and_then(kind) {
        Some(k) if !san.starts_with("O-O") => (Some(k), &san[1..]),
        _ => (None, san),
    };
    if let Some(at) = rest.find('=')
        && let Some(promo) = rest[at + 1..].chars().next().and_then(kind)
    {
        return (lead, &rest[..at + 1], Some(promo), &rest[at + 2..]);
    }
    (lead, rest, None, "")
}

/// What is left of a move once the marks that do not tell moves apart are gone.
fn normalized(text: &str) -> String {
    text.trim()
        .trim_end_matches(['+', '#', '!', '?'])
        .replace('0', "O")
        .replace("e.p.", "")
        .replace('=', "")
}

/// The legal move of `pos` that `text` names, in algebraic notation or in coordinates.
pub fn parse(pos: &Position, text: &str) -> Option<Move> {
    let wanted = normalized(text);
    if wanted.is_empty() {
        return None;
    }
    let moves = legal_moves(pos);
    if let Some(&m) = moves.iter().find(|&&m| normalized(&san_without_check(pos, m)) == wanted) {
        return Some(m);
    }
    // A pawn's file and destination typed without the `x` ("ed5"), or a piece in lower
    // case ("nf3") — forgiving what cannot be misread.
    let lower = wanted.to_ascii_lowercase();
    let found: Vec<Move> = moves
        .iter()
        .copied()
        .filter(|&m| {
            let san = normalized(&san_without_check(pos, m)).to_ascii_lowercase();
            san == lower || san.replace('x', "") == lower.replace('x', "")
        })
        .collect();
    if found.len() == 1 {
        return Some(found[0]);
    }
    // Coordinates, castling written as the king's two squares; long algebraic too
    // ("Ng1f3", "e2-e4"), the piece's letter and the separator dropped.
    let mut coords: String = lower.chars().filter(|&c| c != '-' && c != 'x').collect();
    if coords.len() >= 5 && coords.starts_with(['n', 'b', 'r', 'q', 'k']) {
        coords.remove(0);
    }
    moves
        .into_iter()
        .find(|m| m.to_uci() == coords || m.to_uci_960(true) == coords)
}

/// The result as PGN writes it.
pub fn result_tag(outcome: Option<Outcome>, resigned: Option<crate::types::Color>, draw_agreed: bool) -> &'static str {
    use crate::types::Color;
    if let Some(loser) = resigned {
        return if loser == Color::White { "0-1" } else { "1-0" };
    }
    if draw_agreed {
        return "1/2-1/2";
    }
    match outcome {
        Some(Outcome::Checkmate(Color::White)) | Some(Outcome::Flag(Color::Black)) => "1-0",
        Some(Outcome::Checkmate(Color::Black)) | Some(Outcome::Flag(Color::White)) => "0-1",
        Some(Outcome::Stalemate) | Some(Outcome::Draw) => "1/2-1/2",
        None => "*",
    }
}

/// The game's moves in algebraic notation, from its start.
pub fn san_list(game: &GameState) -> Vec<String> {
    let mut pos = Position::from_fen(&game.start_fen).expect("the start position parsed once");
    game.moves
        .iter()
        .map(|&m| {
            let s = to_san(&pos, m);
            pos.make_move(m);
            s
        })
        .collect()
}

/// The game as PGN: the seven tags, the position it started from if it is not the
/// initial one, then the moves wrapped at 80 columns.
pub fn to_pgn(game: &GameState, tags: &[(&str, String)], result: &str) -> String {
    let mut out = String::new();
    for (name, value) in tags {
        let value = value.replace('\\', "\\\\").replace('"', "\\\"");
        out.push_str(&format!("[{name} \"{value}\"]\n"));
    }
    out.push_str(&format!("[Result \"{result}\"]\n"));
    if game.start_fen != STARTPOS {
        out.push_str("[SetUp \"1\"]\n");
        out.push_str(&format!("[FEN \"{}\"]\n", game.start_fen));
    }
    out.push('\n');
    let start = Position::from_fen(&game.start_fen).expect("the start position parsed once");
    let mut number = (start.game_ply() / 2 + 1) as usize;
    let mut white = start.side_to_move == crate::types::Color::White;
    let mut words = Vec::new();
    for (i, san) in san_list(game).into_iter().enumerate() {
        if white {
            words.push(format!("{number}."));
        } else if i == 0 {
            words.push(format!("{number}..."));
        }
        words.push(san);
        if !white {
            number += 1;
        }
        white = !white;
    }
    words.push(result.to_string());
    let mut line = String::new();
    for w in words {
        if !line.is_empty() && line.len() + 1 + w.len() > 80 {
            out.push_str(&line);
            out.push('\n');
            line.clear();
        }
        if !line.is_empty() {
            line.push(' ');
        }
        line.push_str(&w);
    }
    out.push_str(&line);
    out.push('\n');
    out
}

/// The first game of a PGN text: where it starts and its main line. Comments,
/// variations, annotation glyphs and move numbers are skipped; it stops at the first
/// move that is not legal.
pub fn from_pgn(text: &str) -> Option<GameState> {
    let mut fen = None;
    let mut body = String::new();
    let mut in_moves = false;
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with('[') && !in_moves {
            if let Some(rest) = t.strip_prefix("[FEN \"") {
                fen = rest.strip_suffix("\"]").map(str::to_string);
            }
            continue;
        }
        if t.starts_with('[') && in_moves {
            break; // the next game's tags
        }
        if !t.is_empty() {
            in_moves = true;
        }
        if !t.starts_with('%') {
            body.push_str(line);
            body.push('\n');
        }
    }
    let mut game = GameState::from_fen(fen.as_deref().unwrap_or(STARTPOS))?;
    // Comments and variations out, keeping the main line.
    let mut clean = String::with_capacity(body.len());
    let (mut depth, mut brace, mut semicolon) = (0, false, false);
    for c in body.chars() {
        match c {
            '\n' if semicolon => semicolon = false,
            _ if semicolon => {}
            '{' => brace = true,
            '}' => brace = false,
            _ if brace => {}
            ';' => semicolon = true,
            '(' => depth += 1,
            ')' => depth -= 1,
            _ if depth > 0 => {}
            _ => clean.push(c),
        }
    }
    for token in clean.split_whitespace() {
        // "12." or "12..." glued to the move or alone.
        let token = token.trim_start_matches(|c: char| c.is_ascii_digit() || c == '.');
        if token.is_empty() || token.starts_with('$') {
            continue;
        }
        if matches!(token, "1-0" | "0-1" | "1/2-1/2" | "*") {
            break;
        }
        match parse(&game.pos, token) {
            Some(m) if game.outcome.is_none() => game.play(m),
            _ => break,
        }
    }
    Some(game)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn play(game: &mut GameState, moves: &[&str]) {
        for text in moves {
            let m = parse(&game.pos, text).unwrap_or_else(|| panic!("{text} must be legal"));
            game.play(m);
        }
    }

    #[test]
    fn moves_are_written_as_players_write_them() {
        let mut g = GameState::new();
        play(&mut g, &["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Bxc6", "dxc6", "O-O"]);
        assert_eq!(
            san_list(&g),
            ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Bxc6", "dxc6", "O-O"]
        );
        // Two knights that can reach d2: told apart by their file.
        let g = GameState::from_fen("4k3/8/8/8/8/8/8/1N2KN2 w - - 0 1").unwrap();
        let m = parse(&g.pos, "Nbd2").unwrap();
        assert_eq!(to_san(&g.pos, m), "Nbd2");
        // Two rooks on one file: by their rank.
        let g = GameState::from_fen("4k3/8/R7/8/8/8/R7/4K3 w - - 0 1").unwrap();
        let m = parse(&g.pos, "R6a4").unwrap();
        assert_eq!(to_san(&g.pos, m), "R6a4");
    }

    #[test]
    fn checks_mates_promotions_and_en_passant() {
        let mut g = GameState::new();
        play(&mut g, &["f3", "e5", "g4", "Qh4#"]);
        assert_eq!(san_list(&g).last().unwrap(), "Qh4#");
        let g = GameState::from_fen("8/P3k3/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let m = parse(&g.pos, "a8=Q").unwrap();
        assert_eq!(to_san(&g.pos, m), "a8=Q");
        assert_eq!(parse(&g.pos, "a7a8n").map(|m| to_san(&g.pos, m)).as_deref(), Some("a8=N"));
        let g = GameState::from_fen("4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 1").unwrap();
        let m = parse(&g.pos, "dxe6").unwrap();
        assert_eq!(m.move_type(), MT_EN_PASSANT);
    }

    #[test]
    fn what_is_typed_is_forgiven_where_it_cannot_be_misread() {
        let g = GameState::new();
        for text in ["Nf3", "nf3", "g1f3", "Nf3!?", "Ng1f3"] {
            assert!(parse(&g.pos, text).is_some(), "{text}");
        }
        assert!(parse(&g.pos, "Nf4").is_none());
        assert!(parse(&g.pos, "").is_none());
        let g = GameState::from_fen("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1").unwrap();
        assert!(parse(&g.pos, "0-0-0").is_some());
        assert!(parse(&g.pos, "e1g1").is_some());
    }

    #[test]
    fn figurines_replace_the_letters_of_pieces_only() {
        assert_eq!(figurine("Nf3", true), "♘f3");
        assert_eq!(figurine("Bxb5+", false), "♝xb5+");
        assert_eq!(figurine("bxc6", true), "bxc6");
        assert_eq!(figurine("e8=Q#", true), "e8=♕#");
        assert_eq!(figurine("O-O", false), "O-O");
        assert_eq!(pieces_in("Nbd2"), (Some(PieceType::Knight), "bd2", None, ""));
        assert_eq!(pieces_in("exd8=N+"), (None, "exd8=", Some(PieceType::Knight), "+"));
        assert_eq!(pieces_in("O-O-O"), (None, "O-O-O", None, ""));
    }

    #[test]
    fn a_game_survives_a_round_trip_through_pgn() {
        let mut g = GameState::new();
        play(&mut g, &["d4", "d5", "c4", "e6", "Nc3", "Nf6", "Bg5", "Be7"]);
        let pgn = to_pgn(&g, &[("Event", "Test".into())], "*");
        assert!(pgn.contains("1. d4 d5 2. c4 e6 3. Nc3 Nf6 4. Bg5 Be7 *"), "{pgn}");
        let back = from_pgn(&pgn).unwrap();
        assert_eq!(back.moves, g.moves);

        // From a set-up position, Black to move; with comments and a variation.
        let fen = "4k3/8/8/8/8/8/4P3/4K3 b - - 0 40";
        let text = format!("[FEN \"{fen}\"]\n\n40... Kd7 {{a comment}} 41. e4 (41. e3 Kc6) Ke6 $1 1/2-1/2\n");
        let g = from_pgn(&text).unwrap();
        assert_eq!(g.start_fen, fen);
        assert_eq!(san_list(&g), ["Kd7", "e4", "Ke6"]);
        let pgn = to_pgn(&g, &[], "*");
        assert!(pgn.contains("[SetUp \"1\"]") && pgn.contains("40... Kd7 41. e4 Ke6"), "{pgn}");
    }
}
