//! Captures without a window: the 3D board rendered on a surfaceless context and
//! written to a PNG, to check the renderer on any machine with a graphics driver.

use std::time::Instant;

use super::board3d::camera::{Camera, PlacedPiece, framed};
use super::board3d::pieces::Kind;
use super::board3d::renderer::{Backend, Lighting, Overlay, Renderer};
use super::board3d::studios::STUDIOS;
use super::headless::Headless;

/// The pieces of a FEN's placement field; `None` if it is not one.
pub fn pieces_from_fen(fen: &str) -> Option<Vec<PlacedPiece>> {
    let mut out = Vec::new();
    let (mut file, mut rank) = (0usize, 7i32);
    for c in fen.chars() {
        match c {
            ' ' => break,
            '/' => {
                rank -= 1;
                if rank < 0 {
                    return None;
                }
                file = 0;
            }
            '1'..='8' => file += c as usize - '0' as usize,
            _ => {
                let kind = match c.to_ascii_lowercase() {
                    'p' => Kind::Pawn,
                    'n' => Kind::Knight,
                    'b' => Kind::Bishop,
                    'r' => Kind::Rook,
                    'q' => Kind::Queen,
                    'k' => Kind::King,
                    _ => return None,
                };
                if file > 7 {
                    return None;
                }
                out.push(PlacedPiece {
                    square: rank as usize * 8 + file,
                    kind,
                    black: c.is_ascii_lowercase(),
                });
                file += 1;
            }
        }
        if file > 8 {
            return None;
        }
    }
    Some(out)
}

/// The 3D board of `fen` at `size` pixels square, `samples` samples a pixel, from `yaw`
/// radians round, traced and denoised by `render` (`Backend::parse`), written to `path`.
pub fn board3d(
    path: &str,
    fen: &str,
    size: i32,
    samples: i32,
    studio: &str,
    yaw: f32,
    render: &str,
) -> Result<(), String> {
    let backend = Backend::parse(render)
        .ok_or_else(|| format!("{render}: not one of gl, optix-denoise, optix-trace, optix"))?;
    let headless = Headless::new()?;
    eprintln!("studio: rendering on {}", headless.device);
    let mut r = Renderer::new(headless.gl.clone())?;
    r.set_backend(backend);
    let pieces = pieces_from_fen(fen).ok_or("not a FEN")?;
    r.set_pieces(&pieces);
    let tallest = r.shapes().iter().map(|s| s.height).fold(0.0, f32::max);
    let camera = framed(
        Camera {
            yaw,
            pitch: 0.95,
            ..Camera::default()
        },
        1.0,
        tallest,
        0.03,
    );
    r.set_camera(camera);
    let studio = super::board3d::studios::index_of(studio);
    r.set_lighting(Lighting {
        studio,
        exposure: STUDIOS[studio].exposure,
        ..Lighting::default()
    });
    r.set_overlay(&Overlay::default());
    r.set_target_samples(samples);
    let start = Instant::now();
    while !r.converged() {
        r.render(size, size, 50.0, 1);
        r.finish();
    }
    eprintln!(
        "studio: {} samples in {:.1} s ({:.2} ms a sample)",
        r.samples(),
        start.elapsed().as_secs_f64(),
        r.pass_ms()
    );
    if backend != Backend::default() {
        let used = r.backend();
        eprintln!(
            "studio: traced by {}, denoised by {}",
            if used.optix_trace { "OptiX" } else { "OpenGL" },
            if used.optix_denoise { "OptiX" } else { "the wavelet filter" }
        );
        if let Some(note) = r.backend_note() {
            eprintln!("studio: {note}");
        }
    }
    let rgba = r.read_pixels();
    write_png(path, size as u32, size as u32, rgba)
}

/// The window's icon as the renderer draws it: a white knight seen three-quarters on,
/// close, in the studio's light, `size` pixels square. The rounded frame and the smaller
/// sizes are cut from it afterwards (`.claude/rules/gui.md`).
pub fn icon(path: &str, size: i32, samples: i32) -> Result<(), String> {
    use super::board3d::camera::square_centre;
    let headless = Headless::new()?;
    let mut r = Renderer::new(headless.gl.clone())?;
    let square = 27; // d4: the middle of the board, the studio's light falling on it
    r.set_pieces(&[PlacedPiece {
        square,
        kind: Kind::Knight,
        black: false,
    }]);
    let c = square_centre(square);
    r.set_camera(Camera {
        yaw: 0.75,
        pitch: 0.32,
        distance: 2.75,
        target: [c.x, 0.62, c.z],
        ..Camera::default()
    });
    r.set_lighting(Lighting {
        studio: 0,
        exposure: STUDIOS[0].exposure * 1.3,
        ..Lighting::default()
    });
    r.set_overlay(&Overlay::default());
    r.set_target_samples(samples);
    while !r.converged() {
        r.render(size, size, 50.0, 1);
        r.finish();
    }
    write_png(path, size as u32, size as u32, r.read_pixels())
}

/// An opaque RGBA image written as a PNG.
pub fn write_png(path: &str, width: u32, height: u32, rgba: Vec<u8>) -> Result<(), String> {
    let size = resvg::tiny_skia::IntSize::from_wh(width, height).ok_or("an empty image")?;
    let pixmap = resvg::tiny_skia::Pixmap::from_vec(rgba, size).ok_or("a wrong image size")?;
    pixmap.save_png(path).map_err(|e| format!("{path}: {e}"))
}

/// What a capture of the whole window shows: the game, the view, what is open.
pub struct AppShot<'a> {
    pub path: &'a str,
    pub width: u32,
    pub height: u32,
    pub fen: &'a str,
    /// Moves played before the capture, in coordinates, whoever's they are.
    pub moves: &'a str,
    /// A square picked, its piece's moves shown.
    pub select: &'a str,
    pub flat: bool,
    pub sheet: bool,
    pub hint: bool,
    pub resign: bool,
    pub black: bool,
    pub level: u8,
    pub lang: &'a str,
    pub dark: bool,
    pub studio: &'a str,
    /// The moves folded out at the side.
    pub moves_panel: bool,
    /// The clock, an index into the session's choices.
    pub control: usize,
    /// With the about box open.
    pub about: bool,
    /// Taken while a move is played out, halfway.
    pub midflight: bool,
    /// Free play from the position, the editor on it, analysis on (and the depth its first
    /// line must reach before the capture).
    pub free: bool,
    pub edit: bool,
    pub analysis: bool,
    pub analysis_depth: i32,
    /// The finished game reviewed, and the moment of it shown (plies from the start).
    pub review: bool,
    pub view: Option<usize>,
    /// The 3D picture's exposure in stops, and its ambient glow.
    pub brightness: f32,
    pub ambient: f32,
    pub samples: i32,
    /// Frames run before the capture, 16 ms apart.
    pub frames: u32,
    /// Squares clicked one after the other, as a player would (press, release).
    pub clicks: &'a str,
    /// A piece carried from one square to another with the button held.
    pub drag: &'a str,
    /// The dragged piece still held when the capture is taken.
    pub hold: bool,
}

/// One step of the pointer's script in a capture.
#[derive(Clone, Copy)]
enum Pointer {
    Press(usize),
    Release(usize),
    /// On its way from one square to the other, that fraction of the way.
    Carry(usize, usize, f32),
}

struct HeadlessHost {
    gl: std::sync::Arc<eframe::glow::Context>,
    painter: eframe::egui_glow::Painter,
}

impl super::GlHost for HeadlessHost {
    fn gl(&self) -> Option<std::sync::Arc<eframe::glow::Context>> {
        Some(self.gl.clone())
    }

    fn register_texture(&mut self, texture: eframe::glow::Texture) -> eframe::egui::TextureId {
        self.painter.register_native_texture(texture)
    }
}

/// The whole window, drawn by egui into a framebuffer of a context with no window, and
/// written to a PNG.
pub fn app(shot: &AppShot) -> Result<(), String> {
    use eframe::egui;
    use eframe::glow::HasContext;

    use super::app::{Settings, StudioApp, Theme};
    use super::i18n::Lang;
    use crate::play::session::{Session, Setup};
    use crate::play::game::GameState;

    let headless = Headless::new()?;
    eprintln!("studio: drawing on {}", headless.device);
    let gl = headless.gl.clone();
    let painter = eframe::egui_glow::Painter::new(gl.clone(), "", None, true)
        .map_err(|e| format!("egui painter: {e}"))?;
    let mut host = HeadlessHost { gl: gl.clone(), painter };
    let ctx = egui::Context::default();

    let lang = Lang::ALL
        .into_iter()
        .find(|l| format!("{l:?}").eq_ignore_ascii_case(shot.lang))
        .unwrap_or(Lang::En);
    let setup = Setup {
        white: Some(!shot.black),
        level: shot.level,
        control: shot.control,
    };
    let settings = Settings {
        view3d: !shot.flat,
        studio: super::board3d::studios::index_of(shot.studio),
        lang: Some(lang),
        theme: if shot.dark { Theme::Dark } else { Theme::Light },
        setup,
        show_moves: shot.moves_panel,
        brightness: shot.brightness,
        ambient: shot.ambient,
        ..Settings::default()
    };
    let mut app = StudioApp::with(&ctx, settings, None);
    let mut game = GameState::from_fen(shot.fen).ok_or("not a FEN")?;
    for text in shot.moves.split_whitespace() {
        let m = crate::uci::parse_uci_move(&game.pos, text)
            .filter(|m| game.legal.contains(m))
            .ok_or_else(|| format!("{text} is not legal"))?;
        game.play(m);
    }
    app.session = Session::with_engine(game, setup, StudioApp::new_engine(&app.settings));
    app.sheet = shot.sheet.then_some(setup);
    app.about = shot.about;
    app.board3d.target_samples = shot.samples;
    // Short frames to catch a move in flight; long ones to refine a still picture.
    app.board3d.budget_ms = if shot.midflight { 25.0 } else { 200.0 };
    if let Some(sq) = crate::types::Square::from_string(shot.select) {
        app.selected = Some(sq.0 as usize);
    }
    if shot.resign {
        app.session.resign();
    }
    if shot.review {
        app.review();
    }
    if shot.free {
        let fen = app.session.game.pos.to_fen();
        app.start_free_for_shot(&fen);
    }
    if shot.edit {
        app.start_editor_for_shot();
    }
    if shot.analysis {
        app.toggle_analysis_for_shot();
    }

    // The framebuffer egui paints into.
    let (w, h) = (shot.width as i32, shot.height as i32);
    let (fbo, texture) = unsafe {
        let texture = gl.create_texture()?;
        gl.bind_texture(eframe::glow::TEXTURE_2D, Some(texture));
        gl.tex_image_2d(
            eframe::glow::TEXTURE_2D,
            0,
            eframe::glow::RGBA8 as i32,
            w,
            h,
            0,
            eframe::glow::RGBA,
            eframe::glow::UNSIGNED_BYTE,
            eframe::glow::PixelUnpackData::Slice(None),
        );
        let fbo = gl.create_framebuffer()?;
        gl.bind_framebuffer(eframe::glow::FRAMEBUFFER, Some(fbo));
        gl.framebuffer_texture_2d(
            eframe::glow::FRAMEBUFFER,
            eframe::glow::COLOR_ATTACHMENT0,
            eframe::glow::TEXTURE_2D,
            Some(texture),
            0,
        );
        (fbo, texture)
    };

    let start = Instant::now();
    let mut hinted = false;
    let squares = |text: &str| -> Result<Vec<usize>, String> {
        text.split_whitespace()
            .map(|s| {
                crate::types::Square::from_string(s)
                    .map(|q| q.0 as usize)
                    .ok_or(format!("{s} is not a square"))
            })
            .collect()
    };
    let clicks = squares(shot.clicks)?;
    let drag = squares(shot.drag)?;
    if !drag.is_empty() && drag.len() != 2 {
        return Err("--shot-drag takes two squares".into());
    }
    // The pointer's script, from the fourth frame on: each click pressed and released
    // on two frames running; then the drag, pressed on its square, carried in four steps,
    // released on the other unless it is held for the capture.
    let mut script: Vec<(u32, Pointer)> = Vec::new();
    let mut at = 4;
    for &square in &clicks {
        script.push((at, Pointer::Press(square)));
        script.push((at + 1, Pointer::Release(square)));
        at += 6;
    }
    if let [from, to] = drag[..] {
        script.push((at, Pointer::Press(from)));
        for step in 1..=4 {
            script.push((at + step, Pointer::Carry(from, to, step as f32 / 4.0)));
        }
        if !shot.hold {
            script.push((at + 5, Pointer::Release(to)));
        }
        at += 10;
    }
    let script_done = at;
    for frame in 0..shot.frames {
        if shot.hint && !hinted && frame >= 2 && app.session.humans_turn() {
            app.hint();
            hinted = true;
        }
        let mut events = Vec::new();
        for (_, action) in script.iter().filter(|(f, _)| *f == frame) {
            let button = |pos, pressed| egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            };
            match *action {
                Pointer::Press(sq) | Pointer::Release(sq) => {
                    if let Some(pos) = app.square_on_screen(sq) {
                        events.push(egui::Event::PointerMoved(pos));
                        events.push(button(pos, matches!(action, Pointer::Press(_))));
                    }
                }
                Pointer::Carry(from, to, t) => {
                    if let (Some(a), Some(b)) = (app.square_on_screen(from), app.square_on_screen(to)) {
                        events.push(egui::Event::PointerMoved(a + (b - a) * t));
                    }
                }
            }
        }
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(shot.width as f32, shot.height as f32),
            )),
            time: Some(start.elapsed().as_secs_f64()),
            events,
            ..Default::default()
        };
        let out = ctx.run_ui(raw, |ui| app.frame_ui(ui, &mut host));
        let primitives = ctx.tessellate(out.shapes, out.pixels_per_point);
        unsafe {
            gl.bind_framebuffer(eframe::glow::FRAMEBUFFER, Some(fbo));
            gl.viewport(0, 0, w, h);
            let bg = ctx.global_style().visuals.panel_fill;
            gl.clear_color(
                f32::from(bg.r()) / 255.0,
                f32::from(bg.g()) / 255.0,
                f32::from(bg.b()) / 255.0,
                1.0,
            );
            gl.clear(eframe::glow::COLOR_BUFFER_BIT);
        }
        host.painter.paint_and_update_textures(
            [shot.width, shot.height],
            out.pixels_per_point,
            &primitives,
            &out.textures_delta,
        );
        unsafe { gl.finish() };
        // Once the review is in, the moment asked for is shown, and drawn for a few
        // frames before the capture.
        let wanted = shot.view.filter(|&v| v < app.session.game.moves.len());
        let mut settling = false;
        if shot.review && !app.session.reviewing() && app.session.review.is_some() && app.viewing != wanted {
            app.viewing = wanted;
            settling = true;
        }
        let busy = app.board3d.refining()
            || app.session.engine_thinking()
            || app.session.hint_pending()
            || app.session.reviewing()
            || settling
            || app.analyzer.as_ref().is_some_and(|a| a.snapshot().depth < shot.analysis_depth);
        if shot.midflight
            && frame > script_done
            && app.board3d.playing_progress().is_some_and(|p| (0.35..0.65).contains(&p))
        {
            break;
        }
        if frame + 1 >= shot.frames.min(8) && !busy && frame > script_done && !shot.midflight {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(16));
    }

    let mut rgba = vec![0u8; (w * h * 4) as usize];
    unsafe {
        gl.bind_framebuffer(eframe::glow::FRAMEBUFFER, Some(fbo));
        gl.pixel_store_i32(eframe::glow::PACK_ALIGNMENT, 1);
        gl.read_pixels(
            0,
            0,
            w,
            h,
            eframe::glow::RGBA,
            eframe::glow::UNSIGNED_BYTE,
            eframe::glow::PixelPackData::Slice(Some(&mut rgba)),
        );
    }
    // Rows bottom up, and every pixel opaque.
    let row = (w * 4) as usize;
    let mut flipped = Vec::with_capacity(rgba.len());
    for y in (0..h as usize).rev() {
        flipped.extend_from_slice(&rgba[y * row..(y + 1) * row]);
    }
    for px in flipped.chunks_exact_mut(4) {
        px[3] = 255;
    }
    // The renderer gives its objects back while the context is current.
    app.board3d = super::board3d::view::Board3dView::default();
    host.painter.destroy();
    unsafe {
        gl.delete_framebuffer(fbo);
        gl.delete_texture(texture);
    }
    write_png(shot.path, shot.width, shot.height, flipped)
}
