//! Setting up a position: pieces put down, taken off, carried; the side to move. Castling
//! rights follow from where the kings and rooks stand, and the position is checked only
//! when it is played from.

use crate::position::Position;
use crate::types::{Color, Piece};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Editor {
    pub board: [Piece; 64],
    pub white_to_move: bool,
    /// The piece a click puts down; `None`: a click takes a piece off.
    pub brush: Option<Piece>,
}

impl Editor {
    pub fn from_position(pos: &Position) -> Editor {
        Editor {
            board: pos.board,
            white_to_move: pos.side_to_move == Color::White,
            brush: Some(Piece::WHITE_PAWN),
        }
    }

    /// A click on `square`: the brush's piece put down, or taken off again if it is
    /// already there; with no brush, whatever stands there taken off.
    pub fn click(&mut self, square: usize) {
        debug_assert!(square < 64);
        let here = &mut self.board[square];
        *here = match self.brush {
            Some(p) if *here != p => p,
            _ => Piece::NONE,
        };
    }

    /// A piece carried from one square to another, taking what stood there; off the board,
    /// taken away.
    pub fn carry(&mut self, from: usize, to: Option<usize>) {
        let piece = std::mem::replace(&mut self.board[from], Piece::NONE);
        if let Some(to) = to {
            self.board[to] = piece;
        }
    }

    pub fn clear(&mut self) {
        self.board = [Piece::NONE; 64];
    }

    /// The position as a FEN: castling allowed wherever a king and a rook still stand on
    /// their first squares, no en passant, the move counters reset.
    pub fn fen(&self) -> String {
        let mut placement = String::new();
        for rank in (0..8).rev() {
            let mut empty = 0;
            for file in 0..8 {
                let p = self.board[rank * 8 + file];
                if p == Piece::NONE {
                    empty += 1;
                } else {
                    if empty > 0 {
                        placement.push_str(&empty.to_string());
                        empty = 0;
                    }
                    placement.push(p.to_char());
                }
            }
            if empty > 0 {
                placement.push_str(&empty.to_string());
            }
            if rank > 0 {
                placement.push('/');
            }
        }
        let at = |sq: usize, p: Piece| self.board[sq] == p;
        let mut castling = String::new();
        if at(4, Piece::WHITE_KING) {
            if at(7, Piece::WHITE_ROOK) {
                castling.push('K');
            }
            if at(0, Piece::WHITE_ROOK) {
                castling.push('Q');
            }
        }
        if at(60, Piece::BLACK_KING) {
            if at(63, Piece::BLACK_ROOK) {
                castling.push('k');
            }
            if at(56, Piece::BLACK_ROOK) {
                castling.push('q');
            }
        }
        if castling.is_empty() {
            castling.push('-');
        }
        let side = if self.white_to_move { 'w' } else { 'b' };
        format!("{placement} {side} {castling} - 0 1")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::play::game::{GameState, STARTPOS};

    #[test]
    fn the_initial_position_comes_back_as_it_went_in() {
        let e = Editor::from_position(&Position::from_fen(STARTPOS).unwrap());
        assert_eq!(e.fen(), STARTPOS);
    }

    #[test]
    fn pieces_are_put_down_taken_off_and_carried() {
        let mut e = Editor::from_position(&Position::from_fen(STARTPOS).unwrap());
        e.clear();
        e.brush = Some(Piece::WHITE_KING);
        e.click(4);
        e.brush = Some(Piece::BLACK_KING);
        e.click(60);
        e.click(60); // a second click takes it off again
        assert_eq!(e.board[60], Piece::NONE);
        e.click(62);
        e.brush = Some(Piece::WHITE_ROOK);
        e.click(7);
        e.carry(7, Some(15));
        assert_eq!(e.board[15], Piece::WHITE_ROOK);
        e.brush = None;
        e.click(15);
        assert_eq!(e.board[15], Piece::NONE);
        let fen = e.fen();
        assert_eq!(fen, "6k1/8/8/8/8/8/8/4K3 w - - 0 1");
        assert!(GameState::from_fen(&fen).is_some());
        // Without a black king, nothing can be played.
        e.click(62);
        e.brush = None;
        e.board[62] = Piece::NONE;
        assert!(GameState::from_fen(&e.fen()).is_none());
    }
}
