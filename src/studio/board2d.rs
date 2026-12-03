//! The flat board: squares, coordinates inside the edge squares, pieces that slide to
//! their new squares, a taken piece fading out.

use eframe::egui::{
    self, Align2, Color32, FontId, PointerButton, Pos2, Rect, Sense, Shape, Stroke, Ui, Vec2,
};

use super::board::{Changes, Gestures, Palette, Rgba, Scene, changes_between, colours};
use super::pieces2d::PieceSet;
use crate::types::Piece;

/// The time a piece takes to slide to its square, in seconds.
const SLIDE_SECONDS: f64 = 0.18;

fn colour(c: Rgba) -> Color32 {
    Color32::from_rgba_unmultiplied(c[0], c[1], c[2], c[3])
}

#[derive(Default)]
pub struct Board2d {
    /// The pieces as last drawn, to see what moved.
    shown: Option<[Piece; 64]>,
    changes: Changes,
    started: f64,
    /// The next change is a piece dropped by hand: it is already where it goes.
    pub dropped: bool,
}

impl Board2d {
    fn follow(&mut self, pieces: &[Piece; 64], now: f64) {
        let Some(old) = self.shown.replace(*pieces) else {
            return;
        };
        if old == *pieces {
            return;
        }
        let dropped = std::mem::take(&mut self.dropped);
        self.changes = if dropped {
            Changes::default()
        } else {
            changes_between(&old, pieces).unwrap_or_default()
        };
        self.started = now;
    }

    /// How far the pieces have gone, from 0 to 1, slowing as they arrive.
    fn progress(&mut self, ctx: &egui::Context, now: f64) -> f32 {
        if self.changes.is_empty() {
            return 1.0;
        }
        let t = ((now - self.started) / SLIDE_SECONDS).clamp(0.0, 1.0) as f32;
        if t < 1.0 {
            ctx.request_repaint();
        } else {
            self.changes = Changes::default();
        }
        1.0 - (1.0 - t).powi(3)
    }

    /// Draws the board in a square of `size` points and reports what the pointer did.
    pub fn show(
        &mut self,
        ui: &mut Ui,
        scene: &Scene,
        palette: Palette,
        pieces: &mut PieceSet,
        size: f32,
    ) -> Gestures {
        let sense = if scene.interactive {
            Sense::click_and_drag()
        } else {
            Sense::hover()
        };
        let (response, painter) = ui.allocate_painter(Vec2::splat(size), sense);
        let origin = response.rect.min;
        let sq = size / 8.0;
        let ctx = ui.ctx().clone();
        pieces.keep_only(sq, &ctx);
        let now = ui.input(|i| i.time);
        self.follow(&scene.pieces, now);
        let eased = self.progress(&ctx, now);
        let moving = eased < 1.0;
        let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
        let flipped = scene.flipped;
        let rect_of = |square: usize| {
            let (file, rank) = (square % 8, square / 8);
            let (x, y) = if flipped {
                (7 - file, rank)
            } else {
                (file, 7 - rank)
            };
            Rect::from_min_size(
                Pos2::new(origin.x + x as f32 * sq, origin.y + y as f32 * sq),
                Vec2::splat(sq),
            )
        };
        let square_at = |p: Pos2| -> Option<usize> {
            let (x, y) = ((p.x - origin.x) / sq, (p.y - origin.y) / sq);
            if !(0.0..8.0).contains(&x) || !(0.0..8.0).contains(&y) {
                return None;
            }
            let (x, y) = (x as usize, y as usize);
            Some(if flipped {
                y * 8 + (7 - x)
            } else {
                (7 - y) * 8 + x
            })
        };
        let coord_font = FontId::proportional(sq * 0.2);

        for square in 0..64 {
            let rect = rect_of(square);
            let light = (square % 8 + square / 8) % 2 == 1;
            painter.rect_filled(
                rect,
                0.0,
                colour(if light { palette.light } else { palette.dark }),
            );
            if let Some((from, to)) = scene.last_move
                && (square == from || square == to)
            {
                painter.rect_filled(rect, 0.0, colour(colours::LAST_MOVE));
            }
            if scene.selected == Some(square) {
                painter.rect_filled(rect, 0.0, colour(colours::SELECTED));
            }
            if scene.check == Some(square) {
                painter.circle_filled(rect.center(), sq * 0.48, colour(colours::CHECK));
            }
            if moving {
                for &(_, piece) in self.changes.taken.iter().filter(|(s, _)| *s == square) {
                    let tex = pieces.texture(&ctx, piece, sq);
                    painter.image(tex, rect, uv, Color32::WHITE.gamma_multiply(1.0 - eased));
                }
            }
            let piece = scene.pieces[square];
            let arriving = moving && self.changes.slides.iter().any(|s| s.to == square);
            if piece != Piece::NONE && scene.lifted != Some(square) && !arriving {
                let alpha = if moving && self.changes.back.contains(&square) {
                    eased
                } else {
                    1.0
                };
                let tex = pieces.texture(&ctx, piece, sq);
                painter.image(tex, rect, uv, Color32::WHITE.gamma_multiply(alpha));
            }
            if scene.targets.contains(&square) {
                if piece != Piece::NONE {
                    painter.circle_stroke(
                        rect.center(),
                        sq * 0.46,
                        Stroke::new(sq * 0.07, colour(colours::TARGET)),
                    );
                } else {
                    painter.circle_filled(rect.center(), sq * 0.15, colour(colours::TARGET));
                }
            }
            // The coordinates inside the edge squares, in the other square colour.
            let ink = colour(if light { palette.dark } else { palette.light });
            let (bottom_rank, left_file) = if flipped { (7, 7) } else { (0, 0) };
            if square / 8 == bottom_rank {
                painter.text(
                    Pos2::new(rect.max.x - 2.0, rect.max.y - 1.0),
                    Align2::RIGHT_BOTTOM,
                    (b'a' + (square % 8) as u8) as char,
                    coord_font.clone(),
                    ink,
                );
            }
            if square % 8 == left_file {
                painter.text(
                    Pos2::new(rect.min.x + 2.0, rect.min.y + 1.0),
                    Align2::LEFT_TOP,
                    (b'1' + (square / 8) as u8) as char,
                    coord_font.clone(),
                    ink,
                );
            }
        }
        if moving {
            for slide in &self.changes.slides {
                let (from, to) = (rect_of(slide.from), rect_of(slide.to));
                let rect = from.translate((to.min - from.min) * eased);
                let tex = pieces.texture(&ctx, slide.piece, sq);
                painter.image(tex, rect, uv, Color32::WHITE);
            }
        }
        if let Some((from, to)) = scene.hint {
            arrow(&painter, rect_of(from).center(), rect_of(to).center(), sq, colour(colours::HINT));
        }
        // The weakest line first, so that the best is drawn over it.
        for &(from, to, c) in scene.arrows.iter().rev() {
            arrow(&painter, rect_of(from).center(), rect_of(to).center(), sq, colour(c));
        }
        if let Some((from, to)) = scene.best {
            arrow(&painter, rect_of(from).center(), rect_of(to).center(), sq, colour(colours::BEST));
        }

        // The pointer.
        let pointer = ui.input(|i| i.pointer.interact_pos());
        let press = ui.input(|i| i.pointer.press_origin());
        let mut gestures = Gestures {
            hovered: pointer.and_then(square_at),
            ..Gestures::default()
        };
        if let Some(from) = scene.lifted
            && let Some(p) = pointer
            && scene.pieces[from] != Piece::NONE
        {
            let tex = pieces.texture(&ctx, scene.pieces[from], sq);
            ctx.layer_painter(egui::LayerId::new(egui::Order::Tooltip, response.id))
                .image(tex, Rect::from_center_size(p, Vec2::splat(sq * 1.05)), uv, Color32::WHITE);
        }
        if response.drag_started_by(PointerButton::Primary) {
            gestures.drag_started = press.and_then(square_at);
        }
        if response.drag_stopped_by(PointerButton::Primary) {
            gestures.drag_ended = Some(gestures.hovered);
        }
        if response.clicked_by(PointerButton::Primary) {
            gestures.clicked = gestures.hovered;
        }
        gestures
    }
}

fn arrow(painter: &egui::Painter, a: Pos2, b: Pos2, sq: f32, colour: Color32) {
    let dir = (b - a).normalized();
    let normal = Vec2::new(-dir.y, dir.x);
    let tip = b - dir * sq * 0.15;
    let base = tip - dir * sq * 0.45;
    painter.line_segment([a + dir * sq * 0.2, base], Stroke::new(sq * 0.16, colour));
    painter.add(Shape::convex_polygon(
        vec![tip, base + normal * sq * 0.25, base - normal * sq * 0.25],
        colour,
        Stroke::NONE,
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::position::Position;

    fn pieces(fen: &str) -> [Piece; 64] {
        Position::from_fen(fen).unwrap().board
    }

    #[test]
    fn castling_slides_the_king_and_the_rook() {
        let before = pieces("4k3/8/8/8/8/8/8/4K2R w K - 0 1");
        let after = pieces("4k3/8/8/8/8/8/8/5RK1 b - - 1 1");
        let changes = changes_between(&before, &after).unwrap();
        assert_eq!(changes.slides.len(), 2);
        assert!(changes.taken.is_empty() && changes.back.is_empty());
    }

    #[test]
    fn en_passant_takes_the_pawn_beside() {
        let before = pieces("4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 1");
        let after = pieces("4k3/8/4P3/8/8/8/8/4K3 b - - 0 1");
        let changes = changes_between(&before, &after).unwrap();
        assert_eq!(changes.slides.len(), 1);
        assert_eq!(changes.taken, vec![(36, Piece::BLACK_PAWN)]);
    }

    #[test]
    fn a_new_game_is_shown_at_once() {
        let start = pieces(crate::play::game::STARTPOS);
        let ending = pieces("8/5k2/8/8/8/8/2K5/8 w - - 0 1");
        assert_eq!(changes_between(&start, &ending), None);
    }
}
