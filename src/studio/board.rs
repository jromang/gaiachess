//! What both boards show and what they report back, so that the game neither knows nor
//! cares which of the two is on screen.

use crate::types::{Piece, PieceType};

/// More changes than this at once (a new game, a jump through the moves) are shown
/// without sliding.
const MAX_CHANGES: usize = 6;

/// A piece on its way between two squares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slide {
    pub piece: Piece,
    pub from: usize,
    pub to: usize,
}

/// How the pieces go from one position to the next: those sliding, those taken (fading
/// out where they stood), those back on the board (fading in, as after a take-back).
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Changes {
    pub slides: Vec<Slide>,
    pub taken: Vec<(usize, Piece)>,
    pub back: Vec<usize>,
}

impl Changes {
    pub fn is_empty(&self) -> bool {
        self.slides.is_empty() && self.taken.is_empty() && self.back.is_empty()
    }
}

/// Each piece that appears comes from the nearest square that lost a piece of its kind
/// (for a promotion, a pawn of its side); `None` when too much changed to follow.
pub fn changes_between(old: &[Piece; 64], new: &[Piece; 64]) -> Option<Changes> {
    let differing = |from: &[Piece; 64], to: &[Piece; 64]| -> Vec<(usize, Piece)> {
        (0..64)
            .filter(|&s| from[s] != Piece::NONE && to[s] != from[s])
            .map(|s| (s, from[s]))
            .collect()
    };
    let mut gone = differing(old, new);
    let came = differing(new, old);
    let distance = |a: usize, b: usize| {
        let df = (a % 8) as i32 - (b % 8) as i32;
        let dr = (a / 8) as i32 - (b / 8) as i32;
        df * df + dr * dr
    };
    let mut changes = Changes::default();
    for (to, piece) in came {
        let nearest = |kind: &dyn Fn(Piece) -> bool, gone: &[(usize, Piece)]| {
            gone.iter()
                .enumerate()
                .filter(|(_, (_, p))| kind(*p))
                .min_by_key(|(_, (from, _))| distance(*from, to))
                .map(|(i, _)| i)
        };
        let found = nearest(&|p| p == piece, &gone).or_else(|| {
            nearest(
                &|p| p.color() == piece.color() && p.piece_type() == PieceType::Pawn,
                &gone,
            )
        });
        match found {
            Some(i) => {
                let (from, _) = gone.remove(i);
                changes.slides.push(Slide { piece, from, to });
            }
            None => changes.back.push(to),
        }
    }
    changes.taken = gone;
    let count = changes.slides.len() + changes.taken.len() + changes.back.len();
    (count <= MAX_CHANGES).then_some(changes)
}


/// Straight RGBA.
pub type Rgba = [u8; 4];

/// Everything drawn on the board but the board itself.
pub struct Scene {
    pub pieces: [Piece; 64],
    /// The last move's two squares (the king's for castling).
    pub last_move: Option<(usize, usize)>,
    /// The square of a king in check.
    pub check: Option<usize>,
    /// The square picked, and where its piece may go.
    pub selected: Option<usize>,
    pub targets: Vec<usize>,
    /// A suggested move, drawn as an arrow.
    pub hint: Option<(usize, usize)>,
    /// In a review, the move the engine would have played instead of the last one.
    pub best: Option<(usize, usize)>,
    /// In analysis, the first move of each line, in its colour.
    pub arrows: Vec<(usize, usize, Rgba)>,
    /// The square of the piece held by the pointer, drawn under it rather than on its
    /// square.
    pub lifted: Option<usize>,
    /// Black at the bottom.
    pub flipped: bool,
    /// Whether the pieces answer the pointer: the player's turn, at the end of the game.
    pub interactive: bool,
}

/// What the pointer did on a board this frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Gestures {
    /// A click (press and release without moving) on a square.
    pub clicked: Option<usize>,
    /// A drag begun on a square.
    pub drag_started: Option<usize>,
    /// A drag ended: over a square, or off the board.
    pub drag_ended: Option<Option<usize>>,
    /// The square under the pointer.
    pub hovered: Option<usize>,
}

/// The colours both boards lay over their squares.
pub mod colours {
    use super::Rgba;
    pub const LAST_MOVE: Rgba = [205, 210, 80, 120];
    pub const SELECTED: Rgba = [20, 85, 30, 110];
    pub const TARGET: Rgba = [20, 85, 30, 90];
    pub const CHECK: Rgba = [220, 40, 40, 150];
    pub const HINT: Rgba = [40, 120, 220, 200];
    pub const BEST: Rgba = [40, 150, 70, 190];
    /// The analysis' lines, the best first: one blue, fading.
    pub const LINES: [Rgba; 5] = [
        [40, 120, 220, 210],
        [40, 120, 220, 120],
        [40, 120, 220, 80],
        [40, 120, 220, 60],
        [40, 120, 220, 45],
    ];
}

/// A board's two colours of square.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Palette {
    pub light: Rgba,
    pub dark: Rgba,
}

/// The 2D palettes offered: wood, green, grey.
pub const PALETTES: [Palette; 3] = [
    Palette {
        light: [240, 217, 181, 255],
        dark: [181, 136, 99, 255],
    },
    Palette {
        light: [235, 236, 208, 255],
        dark: [119, 149, 86, 255],
    },
    Palette {
        light: [222, 222, 222, 255],
        dark: [140, 145, 150, 255],
    },
];

/// The scene's pieces as the 3D renderer places them.
pub fn placed(scene: &Scene) -> Vec<super::board3d::camera::PlacedPiece> {
    placed_pieces(&scene.pieces)
}

/// The piece's kind as the 3D renderer knows it.
pub fn kind_of(piece: Piece) -> super::board3d::pieces::Kind {
    use super::board3d::pieces::Kind;
    match piece.piece_type() {
        PieceType::Pawn => Kind::Pawn,
        PieceType::Knight => Kind::Knight,
        PieceType::Bishop => Kind::Bishop,
        PieceType::Rook => Kind::Rook,
        PieceType::Queen => Kind::Queen,
        PieceType::King => Kind::King,
    }
}

/// Pieces on squares as the 3D renderer places them.
pub fn placed_pieces(pieces: &[Piece; 64]) -> Vec<super::board3d::camera::PlacedPiece> {
    use super::board3d::pieces::Kind;
    let mut out = Vec::with_capacity(32);
    for (square, &piece) in pieces.iter().enumerate() {
        if piece == Piece::NONE {
            continue;
        }
        let kind = match piece.piece_type() {
            PieceType::Pawn => Kind::Pawn,
            PieceType::Knight => Kind::Knight,
            PieceType::Bishop => Kind::Bishop,
            PieceType::Rook => Kind::Rook,
            PieceType::Queen => Kind::Queen,
            PieceType::King => Kind::King,
        };
        out.push(super::board3d::camera::PlacedPiece {
            square,
            kind,
            black: piece.color() == crate::types::Color::Black,
        });
    }
    out
}
