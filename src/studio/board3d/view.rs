//! The 3D board as an egui widget: the traced image where a 2D board would be, the
//! scene's marks laid over its squares. A left click picks a square as on the 2D board,
//! and a piece dragged has a ghost under the pointer; the right button held turns round
//! the board, the wheel comes closer, a click of the middle button brings the view back.
//! Flipping the board turns the camera half way round.
//!
//! The image refines while nothing changes, a few milliseconds of the graphics card each
//! frame, then rests.

use std::sync::Arc;
use std::time::{Duration, Instant};

use eframe::egui::{self, PointerButton, Pos2, Rect, Sense, Ui};
use eframe::glow;

use crate::studio::GlHost;

use super::camera::{Camera, framed, ghost_at, ray_at, square_at, square_centre, view_of};
use super::renderer::{Arrow, Backend, Finish, Ghost, Lighting, Mark, Overlay, Renderer};
use super::studios::STUDIOS;
use crate::studio::board::{Changes, Gestures, Scene, changes_between, colours, kind_of, placed_pieces};
use crate::types::Piece;

/// Radians above the board: steeper than a photograph, to play on.
pub const DEFAULT_PITCH: f32 = 0.95;
/// Inside the studio (`trace.frag`: 36 squares round).
const MAX_DISTANCE: f32 = 24.0;
/// Of the graphics card each frame while the image refines.
const BUDGET_MS: f64 = 8.0;
const TURN_TIME: Duration = Duration::from_millis(600);
/// The camera still for that long: the full image.
const STILL_AFTER: Duration = Duration::from_millis(150);
/// Samples a pixel the image refines to: well past the 1024 where the denoiser has faded
/// out entirely (`display.frag`), so that the still image is the path tracer's own.
pub const TARGET_SAMPLES: i32 = 2048;

/// The preview's scale while the camera moves: a whole sample in about 12 ms, from the
/// time of one at full size.
fn preview_scale(full_pass_ms: f64) -> i32 {
    if full_pass_ms <= 0.0 {
        return 2;
    }
    ((full_pass_ms / 12.0).sqrt().ceil() as i32).clamp(2, 6)
}

pub struct Board3dView {
    renderer: Option<Renderer>,
    /// Why there is no renderer, once making one failed.
    pub failed: Option<String>,
    texture: Option<egui::TextureId>,
    /// The half turns' angle shown, and the turn under way.
    yaw: f32,
    yaw_from: f32,
    yaw_to: f32,
    turn_start: Instant,
    flipped: bool,
    placed: bool,
    /// The player's own turn, height and closeness on top.
    yaw_offset: f32,
    pitch: f32,
    zoom: f32,
    shown: Option<Camera>,
    last_move: Instant,
    last_pixels: (i32, i32),
    /// Ms of a whole sample at full size, measured while still.
    full_pass: f64,
    /// Samples a pixel the image refines to, and the GPU time it may take a frame.
    pub target_samples: i32,
    pub budget_ms: f64,
    /// Who traces and who denoises (OptiX with the feature `studio-optix`).
    pub backend: Backend,
    /// The pieces last shown, and the move being played out between two positions.
    known: Option<[Piece; 64]>,
    playing: Option<(Changes, Instant)>,
    /// The next change is a piece put down by hand: it is already where it goes.
    pub dropped: bool,
}

impl Default for Board3dView {
    fn default() -> Board3dView {
        let past = Instant::now() - Duration::from_secs(10);
        Board3dView {
            renderer: None,
            failed: None,
            texture: None,
            yaw: 0.0,
            yaw_from: 0.0,
            yaw_to: 0.0,
            turn_start: past,
            flipped: false,
            placed: false,
            yaw_offset: 0.0,
            pitch: DEFAULT_PITCH,
            zoom: 1.0,
            shown: None,
            last_move: past,
            last_pixels: (0, 0),
            full_pass: 0.0,
            target_samples: TARGET_SAMPLES,
            budget_ms: BUDGET_MS,
            backend: Backend::default(),
            known: None,
            playing: None,
            dropped: false,
        }
    }
}

impl Board3dView {
    /// Whether the board can be drawn; the renderer is made at the first call.
    pub fn available(&mut self, gl: Option<Arc<glow::Context>>) -> bool {
        if self.renderer.is_some() {
            return true;
        }
        if self.failed.is_some() {
            return false;
        }
        match gl.map(Renderer::new) {
            Some(Ok(r)) => {
                self.renderer = Some(r);
                true
            }
            Some(Err(why)) => {
                self.failed = Some(why);
                false
            }
            None => {
                self.failed = Some("the window is not drawn with OpenGL".into());
                false
            }
        }
    }

    /// While the camera moves: frames wanted at a steady pace.
    pub fn moving(&self) -> bool {
        let now = Instant::now();
        now - self.last_move < STILL_AFTER || now - self.turn_start < TURN_TIME
    }

    /// Whether the image is still refining.
    /// The device OptiX runs on, or why it does not; `None` while it is not asked for.
    pub fn backend_note(&self) -> Option<String> {
        self.renderer.as_ref().and_then(Renderer::backend_note)
    }

    pub fn refining(&self) -> bool {
        self.renderer.as_ref().is_some_and(|r| !r.converged())
    }

    /// Where a square is on screen, the board drawn in `rect`: the head of the piece
    /// standing on it, which is what a player clicks, or the square's centre.
    pub fn square_on_screen(&self, square: usize, rect: Rect) -> Option<Pos2> {
        let r = self.renderer.as_ref()?;
        let mut point = super::camera::square_centre(square);
        if let Some(p) = r.pieces().iter().find(|p| p.square == square) {
            point.y = r.shapes()[p.kind.index()].height * 0.8;
        }
        let q = super::camera::project(&view_of(r.camera(), rect.aspect_ratio()), point)?;
        Some(Pos2::new(
            rect.min.x + (q[0] + 1.0) / 2.0 * rect.width(),
            rect.min.y + (1.0 - q[1]) / 2.0 * rect.height(),
        ))
    }

    /// How far the move being played out has gone, from 0 to 1.
    pub fn playing_progress(&self) -> Option<f32> {
        let (changes, start) = self.playing.as_ref()?;
        Some((Instant::now() - *start).as_secs_f32() / play_seconds(changes))
    }

    /// Back to the view from the player's side.
    pub fn reset_view(&mut self) {
        self.yaw_offset = 0.0;
        self.pitch = DEFAULT_PITCH;
        self.zoom = 1.0;
    }

    /// Draws the board filling `rect`, the studio round it; `None` when it cannot be drawn.
    pub fn show(
        &mut self,
        ui: &mut Ui,
        host: &mut dyn GlHost,
        scene: &Scene,
        lighting: Lighting,
        rect: Rect,
    ) -> Option<Gestures> {
        let response = ui.allocate_rect(rect, Sense::click_and_drag());
        if !self.available(host.gl()) {
            return None;
        }
        let rect = response.rect;
        let aspect = rect.aspect_ratio().max(0.1);
        let now = Instant::now();
        let ctx = ui.ctx().clone();

        // The pointer: the wheel nearer or farther, the right button turning round, the
        // middle one back to the start.
        if response.hovered() {
            let wheel = ui.input(|i| i.smooth_scroll_delta.y);
            if wheel != 0.0 {
                self.zoom = (self.zoom * 0.999f32.powf(wheel)).clamp(0.4, 1.6);
            }
        }
        if response.dragged_by(PointerButton::Secondary) {
            let d = response.drag_delta();
            self.yaw_offset -= d.x * 0.006;
            self.pitch = (self.pitch + d.y * 0.004).clamp(0.25, 1.55);
        }
        if response.clicked_by(PointerButton::Middle) || response.double_clicked_by(PointerButton::Secondary) {
            self.reset_view();
        }

        // Flipped: half a turn, always the same way round.
        if !self.placed || scene.flipped != self.flipped {
            let pi = std::f32::consts::PI;
            let target = self.yaw_to
                + if self.placed {
                    pi
                } else if scene.flipped {
                    pi
                } else {
                    0.0
                };
            self.yaw_from = if self.placed { self.yaw } else { target };
            self.yaw_to = target;
            self.turn_start = if self.placed { now } else { now - TURN_TIME };
            self.flipped = scene.flipped;
            self.placed = true;
        }
        let t = ((now - self.turn_start).as_secs_f32() / TURN_TIME.as_secs_f32()).clamp(0.0, 1.0);
        self.yaw = self.yaw_from + (self.yaw_to - self.yaw_from) * t * t * (3.0 - 2.0 * t);

        let r = self.renderer.as_mut().expect("available() made it");
        let tallest = r.shapes().iter().map(|s| s.height).fold(0.0, f32::max);
        let camera = orbit(self.yaw + self.yaw_offset, self.pitch, aspect, tallest, self.zoom);

        // A move is played out: the picture shows the position without the pieces on their
        // way (a piece taken still standing until it is reached), and they travel over it
        // as solid ghosts, lifted a little, the knight leaping.
        if self.known != Some(scene.pieces) {
            let old = self.known.replace(scene.pieces);
            let by_hand = std::mem::take(&mut self.dropped);
            self.playing = old
                .filter(|_| !by_hand)
                .and_then(|old| changes_between(&old, &scene.pieces))
                .filter(|c| !c.slides.is_empty() && c.slides.len() <= 2)
                .map(|c| (c, now));
        }
        let mut travelling = Vec::new();
        let mut shown = scene.pieces;
        if let Some((changes, start)) = &self.playing {
            let t = (now - *start).as_secs_f32() / play_seconds(changes);
            if t >= 1.0 {
                self.playing = None;
            } else {
                let eased = t * t * (3.0 - 2.0 * t);
                for slide in &changes.slides {
                    shown[slide.to] = Piece::NONE;
                }
                for &(square, piece) in &changes.taken {
                    shown[square] = piece;
                }
                for slide in &changes.slides {
                    let (a, b) = (square_centre(slide.from), square_centre(slide.to));
                    let kind = kind_of(slide.piece);
                    let hop = if kind == super::pieces::Kind::Knight { 0.55 } else { 0.12 };
                    travelling.push(Ghost {
                        kind,
                        black: slide.piece.color() == crate::types::Color::Black,
                        x: a.x + (b.x - a.x) * eased,
                        z: a.z + (b.z - a.z) * eased,
                        square: slide.to,
                        lift: hop * (std::f32::consts::PI * t).sin(),
                        opacity: 1.0,
                    });
                }
            }
        }
        r.set_pieces(&placed_pieces(&shown));
        r.set_camera(camera);
        r.set_lighting(lighting);
        r.set_finish(Finish::default());
        r.set_target_samples(self.target_samples);
        r.set_backend(self.backend);
        r.set_overlay(&overlay_of(scene));

        // The pointer's ray; a piece dragged has its ghost where it points.
        let pointer = ui.input(|i| i.pointer.interact_pos());
        let ray_through = |p: Pos2, camera: &Camera| {
            let x = (p.x - rect.min.x) / rect.width() * 2.0 - 1.0;
            let y = 1.0 - (p.y - rect.min.y) / rect.height() * 2.0;
            ray_at(&view_of(camera, aspect), x, y)
        };
        if let (Some(from), Some(p)) = (scene.lifted, pointer)
            && let Some(placed) = r.pieces().iter().find(|pp| pp.square == from)
            && let Some(at) = ghost_at(&ray_through(p, r.camera()))
        {
            travelling.push(Ghost {
                kind: placed.kind,
                black: placed.black,
                x: at[0],
                z: at[1],
                square: from,
                lift: super::camera::GHOST_LIFT,
                opacity: 0.72,
            });
        }
        r.set_ghosts(&travelling);
        let mut gestures = Gestures::default();
        if let Some(p) = pointer.filter(|p| rect.contains(*p)) {
            gestures.hovered = square_at(&ray_through(p, r.camera()), r.pieces(), r.shapes());
        }

        // The pixels: a new size or a moving camera shows a preview at once, then
        // refines.
        let ppp = ctx.pixels_per_point();
        let pixels = (
            (rect.width() * ppp).round().max(1.0) as i32,
            (rect.height() * ppp).round().max(1.0) as i32,
        );
        if self.shown != Some(camera) || pixels != self.last_pixels {
            self.last_move = now;
        }
        self.shown = Some(camera);
        self.last_pixels = pixels;
        // While a move is played out, the picture is traced as a preview, a whole sample at
        // once: at full size the first sample takes several frames on a small graphics chip,
        // and the old picture would stay up meanwhile, the ghost nowhere to be seen.
        let still = now - self.last_move >= STILL_AFTER && self.playing.is_none();
        if still && r.scale() == 1 && r.pass_ms() > 0.0 {
            self.full_pass = r.pass_ms();
        }
        let scale = if still { 1 } else { preview_scale(self.full_pass) };
        r.render(pixels.0, pixels.1, self.budget_ms, scale);
        if self.texture.is_none()
            && let Some(native) = r.texture()
        {
            self.texture = Some(host.register_texture(native));
        }
        if let Some(texture) = self.texture
            && r.width() > 0
        {
            // Rows bottom up.
            let uv = Rect::from_min_max(Pos2::new(0.0, 1.0), Pos2::new(1.0, 0.0));
            egui::Image::new(egui::load::SizedTexture::new(texture, rect.size()))
                .uv(uv)
                .paint_at(ui, rect);
        }
        let moving = now - self.last_move < STILL_AFTER
            || now - self.turn_start < TURN_TIME
            || self.playing.is_some();
        if !r.converged() || moving || response.dragged() {
            ctx.request_repaint();
        }

        if scene.interactive {
            let press = ui.input(|i| i.pointer.press_origin());
            if response.drag_started_by(PointerButton::Primary) {
                gestures.drag_started = press
                    .filter(|p| rect.contains(*p))
                    .and_then(|p| square_at(&ray_through(p, r.camera()), r.pieces(), r.shapes()));
            }
            if response.drag_stopped_by(PointerButton::Primary) {
                gestures.drag_ended = Some(gestures.hovered);
            }
            if response.clicked_by(PointerButton::Primary) {
                gestures.clicked = gestures.hovered;
            }
        }
        Some(gestures)
    }
}

/// How long a move takes to play out: a little longer the farther it goes.
fn play_seconds(changes: &Changes) -> f32 {
    let far = changes
        .slides
        .iter()
        .map(|s| {
            let (df, dr) = ((s.from % 8) as f32 - (s.to % 8) as f32, (s.from / 8) as f32 - (s.to / 8) as f32);
            (df * df + dr * dr).sqrt()
        })
        .fold(0.0, f32::max);
    (0.28 + 0.045 * far).min(0.6)
}

/// The camera turned `yaw` round the board: framed once from White's side, then the whole
/// view turned rigidly about the board's centre, so that the board spins on its own axis.
/// Framing at each angle instead re-centres the board's outline, which changes shape as it
/// turns, and the board sways from side to side. One framing fits every angle: the points
/// it frames (the frame's corners, the pieces' tops over the corner squares) are the same
/// after a quarter turn.
pub fn orbit(yaw: f32, pitch: f32, aspect: f32, tallest: f32, zoom: f32) -> Camera {
    let front = framed(
        Camera {
            yaw: 0.0,
            pitch,
            ..Camera::default()
        },
        aspect,
        tallest,
        // Room above the board for the icons, below it for a word.
        0.07,
    );
    let [x, y, z] = front.target;
    let (sin, cos) = yaw.sin_cos();
    Camera {
        yaw,
        target: [x * cos + z * sin, y, -x * sin + z * cos],
        distance: (front.distance * zoom).min(MAX_DISTANCE),
        ..front
    }
}

/// What the scene lays over the 3D board, as the 2D board lays it.
fn overlay_of(scene: &Scene) -> Overlay {
    let mut o = Overlay {
        mark_colour: colours::TARGET,
        check_colour: colours::CHECK,
        ..Overlay::default()
    };
    if let Some((from, to)) = scene.last_move {
        o.add_tint(from, colours::LAST_MOVE);
        o.add_tint(to, colours::LAST_MOVE);
    }
    if let Some(s) = scene.selected {
        o.add_tint(s, colours::SELECTED);
    }
    if let Some(k) = scene.check {
        o.mark[k] = Mark::Check;
    }
    for &t in &scene.targets {
        o.mark[t] = if scene.pieces[t] != Piece::NONE {
            Mark::Ring
        } else {
            Mark::Dot
        };
    }
    for &(from, to, colour) in scene.arrows.iter().rev() {
        o.arrows.push(Arrow {
            from,
            to,
            colour,
            dashed: false,
        });
    }
    for (arrow, colour) in [(scene.hint, colours::HINT), (scene.best, colours::BEST)] {
        if let Some((from, to)) = arrow {
            o.arrows.push(Arrow {
                from,
                to,
                colour,
                dashed: false,
            });
        }
    }
    o
}

/// The lighting of a studio, its exposure moved by `stops` (each one doubling or halving
/// the light) and its ambient glow scaled by `ambient`.
pub fn lighting_of(studio: usize, stops: f32, ambient: f32) -> Lighting {
    debug_assert!(stops.is_finite() && ambient >= 0.0);
    let studio = studio.min(STUDIOS.len() - 1);
    Lighting {
        studio,
        exposure: STUDIOS[studio].exposure * stops.exp2(),
        ambient,
        ..Lighting::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::studio::board3d::camera::{project, square_centre, view_of};

    #[test]
    fn turning_round_keeps_the_boards_centre_where_it_was_on_screen() {
        let aspect = 1.6;
        let centre = |yaw: f32| {
            let c = orbit(yaw, DEFAULT_PITCH, aspect, 1.65, 1.0);
            let mid = (square_centre(27) + square_centre(36)) * 0.5;
            project(&view_of(&c, aspect), mid).unwrap()
        };
        let still = centre(0.0);
        for yaw in [0.3, 0.8, 1.6, 2.5, 3.14159] {
            let p = centre(yaw);
            assert!((p[0] - still[0]).abs() < 1e-4 && (p[1] - still[1]).abs() < 1e-4, "{yaw}: {p:?}");
        }
    }
}
