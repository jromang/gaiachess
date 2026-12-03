//! The studio's icons, drawn as thin strokes: crisp at any size, the colour of the text,
//! and no font to depend on. An icon button has no background: only its ink darkens
//! under the pointer.

use eframe::egui::{self, Color32, Painter, Pos2, Rect, Response, Sense, Shape, Stroke, Ui, Vec2};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Icon {
    Menu,
    New,
    Undo,
    Redo,
    Hint,
    Flip,
    /// The 3D view.
    Cube,
    /// The 2D view.
    Grid,
    Moves,
    First,
    Prev,
    Next,
    Last,
    Check,
    /// Analysis: a magnifying glass.
    Analysis,
}

/// Draws `icon` inside `r`.
pub fn paint(p: &Painter, r: Rect, icon: Icon, colour: Color32) {
    let w = (r.width() / 14.0).max(1.2);
    let stroke = Stroke::new(w, colour);
    // A point of the icon's box, from 0 to 1 on each side.
    let at = |x: f32, y: f32| Pos2::new(r.left() + x * r.width(), r.top() + y * r.height());
    let line = |a: Pos2, b: Pos2| p.line_segment([a, b], stroke);
    let poly = |points: Vec<Pos2>| p.add(Shape::line(points, stroke));
    let arc = |cx: f32, cy: f32, radius: f32, from_deg: f32, to_deg: f32, mirror: bool| {
        let steps = 24;
        (0..=steps)
            .map(|i| {
                let t = (from_deg + (to_deg - from_deg) * i as f32 / steps as f32).to_radians();
                let x = cx + radius * t.cos();
                at(if mirror { 1.0 - x } else { x }, cy - radius * t.sin())
            })
            .collect::<Vec<_>>()
    };
    match icon {
        Icon::Menu => {
            for y in [0.26, 0.5, 0.74] {
                line(at(0.16, y), at(0.84, y));
            }
        }
        Icon::New => {
            line(at(0.5, 0.18), at(0.5, 0.82));
            line(at(0.18, 0.5), at(0.82, 0.5));
        }
        Icon::Undo | Icon::Redo => {
            let mirror = icon == Icon::Redo;
            // An arc over the top, its arrow at the left end pointing down.
            poly(arc(0.52, 0.58, 0.3, 180.0, -70.0, mirror));
            let x = |v: f32| if mirror { 1.0 - v } else { v };
            let tip = at(x(0.22), 0.62);
            line(tip, at(x(0.08), 0.46));
            line(tip, at(x(0.36), 0.46));
        }
        Icon::Hint => {
            poly(arc(0.5, 0.4, 0.25, -50.0, 230.0, false));
            line(at(0.34, 0.59), at(0.4, 0.72));
            line(at(0.66, 0.59), at(0.6, 0.72));
            line(at(0.4, 0.72), at(0.6, 0.72));
            line(at(0.42, 0.85), at(0.58, 0.85));
        }
        Icon::Flip => {
            line(at(0.34, 0.84), at(0.34, 0.16));
            line(at(0.34, 0.16), at(0.2, 0.32));
            line(at(0.34, 0.16), at(0.48, 0.32));
            line(at(0.66, 0.16), at(0.66, 0.84));
            line(at(0.66, 0.84), at(0.52, 0.68));
            line(at(0.66, 0.84), at(0.8, 0.68));
        }
        Icon::Cube => {
            let hex = vec![
                at(0.5, 0.12),
                at(0.85, 0.31),
                at(0.85, 0.69),
                at(0.5, 0.88),
                at(0.15, 0.69),
                at(0.15, 0.31),
                at(0.5, 0.12),
            ];
            poly(hex);
            let c = at(0.5, 0.5);
            line(c, at(0.15, 0.31));
            line(c, at(0.85, 0.31));
            line(c, at(0.5, 0.88));
        }
        Icon::Grid => {
            let (a, m, b) = (0.18, 0.5, 0.82);
            p.rect_stroke(
                Rect::from_min_max(at(a, a), at(b, b)),
                1.0,
                stroke,
                egui::StrokeKind::Middle,
            );
            let fill = colour.gamma_multiply(0.55);
            p.rect_filled(Rect::from_min_max(at(a, a), at(m, m)), 0.0, fill);
            p.rect_filled(Rect::from_min_max(at(m, m), at(b, b)), 0.0, fill);
        }
        Icon::Moves => {
            for y in [0.28, 0.5, 0.72] {
                p.circle_filled(at(0.2, y), w * 0.9, colour);
                line(at(0.36, y), at(0.84, y));
            }
        }
        Icon::Analysis => {
            poly(arc(0.43, 0.43, 0.26, 0.0, 360.0, false));
            line(at(0.62, 0.62), at(0.85, 0.85));
        }
        Icon::Check => {
            poly(vec![at(0.16, 0.54), at(0.4, 0.78), at(0.86, 0.26)]);
        }
        Icon::Prev | Icon::Next | Icon::First | Icon::Last => {
            let mirror = matches!(icon, Icon::Next | Icon::Last);
            let x = |v: f32| if mirror { 1.0 - v } else { v };
            poly(vec![at(x(0.62), 0.22), at(x(0.34), 0.5), at(x(0.62), 0.78)]);
            if matches!(icon, Icon::First | Icon::Last) {
                line(at(x(0.24), 0.22), at(x(0.24), 0.78));
            }
        }
    }
}

/// The side of an icon button, in points.
pub const SIZE: f32 = 30.0;

/// The ink of the icons: at rest, and under the pointer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ink {
    pub rest: Color32,
    pub hover: Color32,
}

impl Ink {
    /// The theme's own: its faint text, and its strong.
    pub fn of(ui: &Ui) -> Ink {
        Ink {
            rest: ui.visuals().weak_text_color(),
            hover: ui.visuals().strong_text_color(),
        }
    }

    /// Over a dark picture.
    pub const ON_DARK: Ink = Ink {
        rest: Color32::from_rgba_premultiplied(150, 150, 150, 150),
        hover: Color32::from_rgba_premultiplied(245, 245, 245, 245),
    };

    /// Over a light picture.
    pub const ON_LIGHT: Ink = Ink {
        rest: Color32::from_rgba_premultiplied(70, 70, 70, 170),
        hover: Color32::from_rgba_premultiplied(15, 15, 15, 240),
    };
}

/// A button that is only its icon: faint, darker under the pointer, fainter still when it
/// can do nothing.
pub fn button(ui: &mut Ui, icon: Icon, tip: &str, enabled: bool) -> Response {
    let ink = Ink::of(ui);
    button_inked(ui, icon, tip, enabled, ink)
}

/// The same, in a given ink: over the 3D picture rather than the window.
pub fn button_inked(ui: &mut Ui, icon: Icon, tip: &str, enabled: bool, ink: Ink) -> Response {
    let size = Vec2::splat(SIZE);
    let sense = if enabled { Sense::click() } else { Sense::hover() };
    let (rect, response) = ui.allocate_exact_size(size, sense);
    let colour = if !enabled {
        ink.rest.gamma_multiply(0.35)
    } else if response.hovered() {
        ink.hover
    } else {
        ink.rest
    };
    paint(ui.painter(), rect.shrink(7.0), icon, colour);
    response.on_hover_text(tip)
}

/// The name of a group of options: small capitals in a faint ink, a little air above, so
/// that it reads as a heading and never as something to pick.
pub fn section(ui: &mut Ui, text: &str) {
    ui.add_space(6.0);
    ui.label(
        egui::RichText::new(text.to_uppercase())
            .size(10.5)
            .extra_letter_spacing(0.8)
            .color(ui.visuals().weak_text_color()),
    );
    ui.add_space(1.0);
}

/// One option of a list, set in from its heading: a check before it when it is the one
/// chosen (or, for a setting that is on or off, when it is on), its text darkening under
/// the pointer.
pub fn option(ui: &mut Ui, selected: bool, text: &str) -> Response {
    let width = ui.available_width().max(160.0);
    let (rect, response) = ui.allocate_exact_size(Vec2::new(width, 24.0), Sense::click());
    let v = ui.visuals();
    let colour = if response.hovered() || selected {
        v.strong_text_color()
    } else {
        v.text_color()
    };
    if selected {
        let check = Rect::from_center_size(rect.left_center() + Vec2::new(10.0, 0.0), Vec2::splat(13.0));
        paint(ui.painter(), check, Icon::Check, v.strong_text_color());
    }
    ui.painter().text(
        rect.left_center() + Vec2::new(24.0, 0.0),
        egui::Align2::LEFT_CENTER,
        text,
        egui::FontId::proportional(14.0),
        colour,
    );
    response
}

/// One of a row of choices: the chosen one in a firm ink and underlined, the others
/// faint.
pub fn choice(ui: &mut Ui, selected: bool, text: &str) -> Response {
    let font = egui::FontId::proportional(14.5);
    let galley = ui
        .painter()
        .layout_no_wrap(text.to_owned(), font.clone(), ui.visuals().text_color());
    let size = galley.size() + Vec2::new(14.0, 12.0);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let v = ui.visuals();
    let colour = if selected || response.hovered() {
        v.strong_text_color()
    } else {
        v.weak_text_color()
    };
    ui.painter().text(rect.center() - Vec2::new(0.0, 2.0), egui::Align2::CENTER_CENTER, text, font, colour);
    if selected {
        let y = rect.bottom() - 2.0;
        let half = galley.size().x / 2.0;
        ui.painter().line_segment(
            [Pos2::new(rect.center().x - half, y), Pos2::new(rect.center().x + half, y)],
            Stroke::new(1.5_f32, colour),
        );
    }
    response
}
