//! The 2D pieces: Colin M.L. Burnett's set (GPL 2 or later), embedded as SVG and
//! rasterized at the size the screen needs, one texture per piece and size.

use std::collections::HashMap;

use eframe::egui::{self, ColorImage, Context, TextureHandle, TextureOptions};

use crate::types::Piece;

/// The SVG of each piece, in the order of [`Piece`]'s index (white pawn, black pawn,
/// white knight...).
const SVGS: [&[u8]; 12] = [
    include_bytes!("assets/cburnett/wp.svg"),
    include_bytes!("assets/cburnett/bp.svg"),
    include_bytes!("assets/cburnett/wn.svg"),
    include_bytes!("assets/cburnett/bn.svg"),
    include_bytes!("assets/cburnett/wb.svg"),
    include_bytes!("assets/cburnett/bb.svg"),
    include_bytes!("assets/cburnett/wr.svg"),
    include_bytes!("assets/cburnett/br.svg"),
    include_bytes!("assets/cburnett/wq.svg"),
    include_bytes!("assets/cburnett/bq.svg"),
    include_bytes!("assets/cburnett/wk.svg"),
    include_bytes!("assets/cburnett/bk.svg"),
];

#[derive(Default)]
pub struct PieceSet {
    /// By piece index and size in physical pixels.
    cache: HashMap<(usize, u32), TextureHandle>,
}

impl PieceSet {
    /// The texture of `piece` for a square of `points` on screen, sharp at the screen's
    /// own resolution.
    pub fn texture(&mut self, ctx: &Context, piece: Piece, points: f32) -> egui::TextureId {
        debug_assert!(piece != Piece::NONE, "only a piece has a picture");
        let pixels = (points * ctx.pixels_per_point()).ceil().max(8.0) as u32;
        let key = (piece.index(), pixels);
        self.cache
            .entry(key)
            .or_insert_with(|| {
                ctx.load_texture(
                    format!("piece-{}-{pixels}", piece.index()),
                    rasterize(SVGS[piece.index()], pixels),
                    TextureOptions::LINEAR,
                )
            })
            .id()
    }

    /// Drops the textures of sizes no longer drawn, keeping the one in use.
    pub fn keep_only(&mut self, points: f32, ctx: &Context) {
        let pixels = (points * ctx.pixels_per_point()).ceil().max(8.0) as u32;
        if self.cache.len() > 24 {
            self.cache.retain(|&(_, size), _| size == pixels);
        }
    }
}

fn rasterize(svg: &[u8], size: u32) -> ColorImage {
    let tree = resvg::usvg::Tree::from_data(svg, &resvg::usvg::Options::default())
        .expect("the embedded pieces are valid SVG");
    let svg_size = tree.size();
    let scale = (size as f32 / svg_size.width()).min(size as f32 / svg_size.height());
    let mut pixmap = resvg::tiny_skia::Pixmap::new(size, size).expect("a non-empty piece");
    let dx = (size as f32 - svg_size.width() * scale) / 2.0;
    let dy = (size as f32 - svg_size.height() * scale) / 2.0;
    let transform = resvg::tiny_skia::Transform::from_scale(scale, scale).post_translate(dx, dy);
    resvg::render(&tree, transform, &mut pixmap.as_mut());
    ColorImage::from_rgba_premultiplied([size as usize, size as usize], pixmap.data())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_piece_rasterizes_with_ink_in_it() {
        for svg in SVGS {
            let image = rasterize(svg, 32);
            assert!(image.pixels.iter().any(|p| p.a() > 200), "a piece is not blank");
        }
    }
}
