//! The studio's window: the board filling it, a thin bar of commands above, the moves
//! and the clocks in a panel that folds away, a sheet for a new game.
//!
//! Every command has a key, written in its tooltip; nothing hides in a deep menu.

use std::time::{Duration, Instant};

use eframe::egui::{
    self, Align, Align2, Color32, CornerRadius, Key as K, Layout, Margin, RichText, Ui, Vec2,
};
use eframe::glow;

use super::board::{PALETTES, Scene};
use super::board2d::Board2d;
use super::board3d::view::{Board3dView, lighting_of};
use super::board3d::studios::STUDIOS;
use super::i18n::{Key, Lang, band, studio_name, tr};
use super::icons::{self, Icon};
use super::pieces2d::PieceSet;
use crate::play::session::{CONTROLS, End, Saved, Session, Setup, check_square};
use super::GlHost;
use super::editor::Editor;
use crate::play::analysis::{self, Analyzer, Score};
use crate::play::uci_engine::{EngineOptions, GameEngine, UciEngine};
use crate::play::engine::MAX_LEVEL;
use crate::play::game::GameState;
use crate::play::san;
use crate::types::{Color, MT_CASTLING, MT_PROMOTION, Move, Piece, PieceType, Square};

const SETTINGS_KEY: &str = "settings";
const GAME_KEY: &str = "game";
/// The space between the window's edges and what sits along them.
const MARGIN: f32 = 18.0;
/// How long a passing message stays.
const TOAST: Duration = Duration::from_millis(2500);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Theme {
    #[default]
    System,
    Light,
    Dark,
}

/// The image qualities offered, and the samples a pixel each refines to: below 1024 the
/// denoiser still shows (`display.frag`), past it the picture is the path tracer's own,
/// and the last goes on until the noise is gone for any eye, for a machine with time.
const QUALITIES: [(Key, i32); 3] = [
    (Key::QualityStandard, 512),
    (Key::QualityHigh, crate::studio::board3d::view::TARGET_SAMPLES),
    (Key::QualityMax, 8192),
];

/// The renderers offered, in the order of `Backend::ALL`.
#[cfg(feature = "studio-optix")]
const RENDERERS: [Key; 4] = [
    Key::RenderGl,
    Key::RenderOptixDenoise,
    Key::RenderOptixTrace,
    Key::RenderOptixBoth,
];

/// The renderer a first start picks: OptiX for both steps where the build has it, which
/// draws with OpenGL on any machine where OptiX cannot run.
const DEFAULT_RENDERER: usize = if cfg!(feature = "studio-optix") { 3 } else { 0 };

/// What the studio remembers from one start to the next, besides the game.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Settings {
    pub view3d: bool,
    pub studio: usize,
    pub palette: usize,
    pub theme: Theme,
    /// `None`: the machine's.
    pub lang: Option<Lang>,
    /// The moves folded out at the side: never kept, the window always opens on the
    /// board alone.
    #[serde(skip)]
    pub show_moves: bool,
    pub setup: Setup,
    pub sound: bool,
    /// The 3D picture's exposure, in stops either side of the studio's own.
    pub brightness: f32,
    /// The studio's ambient glow, 1 as it was set.
    pub ambient: f32,
    /// How far the 3D picture refines when still: an index into `QUALITIES`.
    pub quality: usize,
    /// Who traces the 3D picture and who denoises it: an index into `RENDERERS` (OptiX
    /// only in a build with the feature `studio-optix`).
    pub renderer: usize,
    /// Moves written with piece symbols (♘f3) rather than letters.
    pub figurines: bool,
    /// The analysis' threads (0: every one the machine has) and lines.
    pub analysis_threads: usize,
    pub analysis_lines: usize,
    /// The analysis' arrows, and the review's better move, drawn on the board.
    pub arrows: bool,
    /// The engine's options, for the game and the analysis (`analysis_threads` is the
    /// threads of both).
    pub hash_mb: usize,
    pub ponder: bool,
    pub syzygy: String,
    pub nalimov: String,
    pub online_tb: bool,
    pub show_wdl: bool,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            view3d: true,
            studio: 0,
            palette: 0,
            theme: Theme::System,
            lang: None,
            show_moves: false,
            setup: Setup::default(),
            sound: true,
            brightness: 0.0,
            ambient: 1.0,
            quality: 1,
            renderer: DEFAULT_RENDERER,
            figurines: true,
            analysis_threads: 0,
            analysis_lines: 3,
            arrows: true,
            hash_mb: 256,
            ponder: true,
            syzygy: String::new(),
            nalimov: String::new(),
            online_tb: false,
            show_wdl: false,
        }
    }
}

/// What the board is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// A game against Gaia.
    Game,
    /// Both sides moved by hand, Gaia silent.
    Free,
    /// A position being set up.
    Edit,
}

pub struct StudioApp {
    pub(crate) settings: Settings,
    pub(crate) lang: Lang,
    pub(crate) session: Session,
    pub(crate) board2d: Board2d,
    pub(crate) board3d: Board3dView,
    pub(crate) pieces: PieceSet,
    /// The square picked, the piece held by the pointer.
    pub(crate) selected: Option<usize>,
    pub(crate) lifted: Option<usize>,
    /// A pawn's move waiting for the piece it becomes.
    pub(crate) promotion: Option<(usize, usize)>,
    /// The game shown at an earlier move: that many plies.
    pub(crate) viewing: Option<usize>,
    /// The new game sheet, with what it holds so far.
    pub(crate) sheet: Option<Setup>,
    /// The board turned round by the player, on top of the side they play.
    pub(crate) turned: bool,
    pub(crate) banner_closed: bool,
    pub(crate) shortcuts: bool,
    pub(crate) about: bool,
    pub(crate) toast: Option<(String, Instant)>,
    /// Where the board was drawn last, for the captures' clicks.
    pub(crate) board_rect: egui::Rect,
    /// The left edge of the moves while they are folded out, for the handle beside them.
    panel_left: Option<f32>,
    pub(crate) mode: Mode,
    /// The position moved by hand: free play, or a variation tried in analysis from a
    /// moment of a finished game; and the moves taken back from it.
    pub(crate) explore: Option<GameState>,
    explore_redo: Vec<Move>,
    pub(crate) editor: Option<Editor>,
    /// The analysing engine, while analysis is on, and the position it was given.
    pub(crate) analyzer: Option<Analyzer>,
    analysed: String,
    /// The sound card, if there is one and sounds are wanted at all.
    pub(crate) audio: Option<crate::sound::audio::Audio>,
    /// The plies and the end already heard, so that each move sounds once.
    heard: (usize, bool),
    /// Sounds waiting for the piece to land, in 3D, where a move is played out: each with
    /// the group of its variants (the piece) and their number.
    to_sound: Vec<(crate::sound::audio::Sfx, usize, usize)>,
}

impl StudioApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> StudioApp {
        let settings: Settings = cc
            .storage
            .and_then(|s| eframe::get_value(s, SETTINGS_KEY))
            .unwrap_or_default();
        let saved: Option<Saved> = cc.storage.and_then(|s| eframe::get_value(s, GAME_KEY));
        let mut app = StudioApp::with(&cc.egui_ctx, settings, saved.as_ref());
        // Wood, not chiptune: the studio's own sounds, four variants of each.
        app.audio = crate::sound::audio::Audio::load_with(crate::sound::wood::clip, crate::sound::wood::VARIANTS, true);
        app
    }

    /// The studio with those settings, taking up `saved` if it reads.
    pub fn with(ctx: &egui::Context, settings: Settings, saved: Option<&Saved>) -> StudioApp {
        let restored = saved.and_then(|s| Session::restore_with(s, Self::new_engine(&settings)));
        let first_start = restored.is_none();
        let session = restored.unwrap_or_else(|| {
            Session::with_engine(GameState::new(), settings.setup, Self::new_engine(&settings))
        });
        let lang = settings.lang.unwrap_or_else(Lang::detect);
        let mut app = StudioApp {
            lang,
            session,
            board2d: Board2d::default(),
            board3d: Board3dView::default(),
            pieces: PieceSet::default(),
            selected: None,
            lifted: None,
            promotion: None,
            viewing: None,
            sheet: first_start.then_some(settings.setup),
            turned: false,
            banner_closed: false,
            shortcuts: false,
            about: false,
            toast: None,
            board_rect: egui::Rect::NOTHING,
            panel_left: None,
            mode: Mode::Game,
            explore: None,
            explore_redo: Vec::new(),
            editor: None,
            analyzer: None,
            analysed: String::new(),
            audio: None,
            heard: (0, false),
            to_sound: Vec::new(),
            settings,
        };
        app.heard = (app.session.game.moves.len(), app.session.end().is_some());
        app.apply_theme(ctx);
        style(ctx);
        app
    }

    /// The options the engines get from the settings.
    fn engine_options(settings: &Settings) -> EngineOptions {
        EngineOptions {
            hash_mb: settings.hash_mb,
            threads: match settings.analysis_threads {
                0 => analysis::default_threads(),
                n => n,
            },
            ponder: settings.ponder,
            syzygy: settings.syzygy.clone(),
            nalimov: settings.nalimov.clone(),
            online_tb: settings.online_tb,
        }
    }

    /// A game engine: this program over UCI, or, if it cannot be started, the engine kept
    /// in this process.
    pub(crate) fn new_engine(settings: &Settings) -> Box<dyn GameEngine> {
        match UciEngine::spawn(&Self::engine_options(settings)) {
            Ok(e) => Box::new(e),
            Err(_) => Box::new(crate::play::engine::Engine::spawn()),
        }
    }

    fn t(&self, key: Key) -> &'static str {
        tr(self.lang, key)
    }

    fn apply_theme(&self, ctx: &egui::Context) {
        ctx.set_theme(match self.settings.theme {
            Theme::System => egui::ThemePreference::System,
            Theme::Light => egui::ThemePreference::Light,
            Theme::Dark => egui::ThemePreference::Dark,
        });
    }

    fn say(&mut self, text: impl Into<String>) {
        self.toast = Some((text.into(), Instant::now()));
    }

    fn flipped(&self) -> bool {
        (self.session.human == Color::Black) != self.turned
    }

    fn reset_picking(&mut self) {
        self.selected = None;
        self.lifted = None;
        self.promotion = None;
    }

    fn start(&mut self, setup: Setup) {
        self.settings.setup = setup;
        self.session = Session::with_engine(GameState::new(), setup, Self::new_engine(&self.settings));
        self.after_new_game();
    }

    fn start_from(&mut self, game: GameState) {
        let mut setup = self.session.setup();
        setup.white = Some(game.pos.side_to_move == Color::White);
        self.session = Session::with_engine(game, setup, Self::new_engine(&self.settings));
        self.after_new_game();
    }

    /// Notes the sound of what just happened on the board: a piece put down or taken, a
    /// check, the end. Taking moves back, or a jump through the game, is silent.
    fn listen(&mut self) {
        use crate::sound::audio::Sfx;
        let plies = self.session.game.moves.len();
        let ended = self.session.end().is_some();
        let (heard_plies, heard_end) = std::mem::replace(&mut self.heard, (plies, ended));
        if self.audio.is_none() || !self.settings.sound {
            return;
        }
        // A reply played at once — a book move in the frame after the player's — comes
        // with the player's move: only the last one sounds, both pieces landing together.
        if plies > heard_plies && plies <= heard_plies + 2 {
            let last = plies - 1;
            let (before, _) = self.session.position_at(last);
            let m = self.session.game.moves[last];
            let check = self.session.game.pos.in_check() && !ended;
            self.note_move(&before, m, check, false);
        }
        if ended && !heard_end {
            self.to_sound.push((Sfx::JingleMate, 0, usize::MAX));
        }
    }

    /// Notes the sound of `m` played from `before`: the moved piece's knock (the king's
    /// when castling), or a capture's two; then a check, or the end of the game.
    fn note_move(&mut self, before: &crate::position::Position, m: Move, check: bool, ended: bool) {
        let taken = crate::play::game::captured_square(before, m).is_some();
        let piece = before.board[m.from_sq().0 as usize];
        debug_assert!(piece != Piece::NONE);
        self.note_piece(piece, taken);
        if ended {
            self.to_sound.push((crate::sound::audio::Sfx::JingleMate, 0, usize::MAX));
        } else if check {
            self.to_sound.push((crate::sound::audio::Sfx::JingleCheck, 0, usize::MAX));
        }
    }

    /// Notes the knock of `piece` put down, taking another or not.
    fn note_piece(&mut self, piece: Piece, taken: bool) {
        use crate::sound::audio::Sfx;
        if piece == Piece::NONE || self.audio.is_none() || !self.settings.sound {
            return;
        }
        let kind = piece.piece_type() as usize;
        let takes = crate::sound::wood::TAKES as usize;
        self.to_sound.push((if taken { Sfx::Capture } else { Sfx::Land }, kind, takes));
    }

    /// Plays `m` in the game explored by hand, with its sound.
    fn explore_play(&mut self, m: Move) -> bool {
        let Some(g) = self.explore.as_mut() else { return false };
        if !g.legal.contains(&m) {
            return false;
        }
        let before = g.pos.clone();
        g.play(m);
        let (check, ended) = (g.pos.in_check(), g.legal.is_empty());
        self.note_move(&before, m, check, ended);
        true
    }

    /// Plays the sounds noted, once the piece has landed: at once in 2D, at the end of the
    /// move played out in 3D.
    fn sound_out(&mut self, ctx: &egui::Context) {
        if self.to_sound.is_empty() {
            return;
        }
        if self.settings.view3d && self.board3d.playing_progress().is_some_and(|p| p < 1.0) {
            ctx.request_repaint_after(Duration::from_millis(15));
            return;
        }
        let Some(audio) = self.audio.as_ref().filter(|_| self.settings.sound) else {
            self.to_sound.clear();
            return;
        };
        for (sfx, group, size) in self.to_sound.drain(..) {
            audio.play_in(sfx, group, size);
        }
    }

    fn after_new_game(&mut self) {
        self.mode = Mode::Game;
        self.explore = None;
        self.explore_redo.clear();
        self.editor = None;
        self.analysed.clear();
        self.reset_picking();
        self.viewing = None;
        self.turned = false;
        self.banner_closed = false;
        self.heard = (self.session.game.moves.len(), self.session.end().is_some());
        self.to_sound.clear();
    }

    // ---------------------------------------------------------------- commands

    fn undo(&mut self) {
        self.reset_picking();
        if let Some(g) = self.explore.as_mut() {
            if let Some(&m) = g.moves.last() {
                g.take_back(1);
                self.explore_redo.push(m);
            }
            return;
        }
        if self.mode != Mode::Game {
            return;
        }
        self.viewing = None;
        if self.session.undo() {
            self.banner_closed = false;
        }
    }

    fn redo(&mut self) {
        self.reset_picking();
        if self.explore.is_some() {
            if let Some(m) = self.explore_redo.pop() {
                self.explore_play(m);
            }
            return;
        }
        if self.mode != Mode::Game {
            return;
        }
        self.viewing = None;
        self.session.redo();
    }

    pub(crate) fn hint(&mut self) {
        self.viewing = None;
        self.session.ask_hint();
    }

    fn toggle_view(&mut self) {
        self.settings.view3d = !self.settings.view3d;
        self.lifted = None;
    }

    fn copy_fen(&mut self, ctx: &egui::Context) {
        let pos = match self.viewing {
            Some(plies) => self.session.position_at(plies).0,
            None => self.session.game.pos.clone(),
        };
        ctx.copy_text(pos.to_fen());
        self.say(self.t(Key::Copied));
    }

    fn copy_pgn(&mut self, ctx: &egui::Context) {
        ctx.copy_text(self.session.pgn());
        self.say(self.t(Key::Copied));
    }

    /// A game or a position from text: PGN first, then FEN.
    fn paste(&mut self, text: &str) {
        let text = text.trim();
        let game = if text.contains('[') || text.contains("1.") {
            san::from_pgn(text)
        } else {
            GameState::from_fen(text)
        };
        match game {
            Some(g) => self.start_from(g),
            None => self.say(self.t(Key::PasteFailed)),
        }
    }

    fn open_pgn(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("PGN", &["pgn"])
            .pick_file()
        else {
            return;
        };
        match std::fs::read_to_string(&path).ok().and_then(|t| san::from_pgn(&t)) {
            Some(g) => self.start_from(g),
            None => self.say(self.t(Key::PasteFailed)),
        }
    }

    fn save_pgn(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("PGN", &["pgn"])
            .set_file_name("gaiachess.pgn")
            .save_file()
        else {
            return;
        };
        match std::fs::write(&path, self.session.pgn()) {
            Ok(()) => self.say(self.t(Key::Saved)),
            Err(e) => self.say(e.to_string()),
        }
    }

    /// The position the analysis is looking at.
    fn analysed_position(&self) -> Option<crate::position::Position> {
        match &self.editor {
            Some(e) => crate::position::Position::from_fen(&e.fen()).ok(),
            None => Some(self.shown_position().0),
        }
    }

    /// The analysis' lines: how deep and how fast, then each line's score and first moves;
    /// a click on a line plays its first move.
    fn analysis_block(&mut self, ui: &mut Ui) {
        let Some(a) = &self.analyzer else { return };
        let snap = a.snapshot();
        let Some(pos) = self.analysed_position() else { return };
        icons::section(ui, self.t(Key::Analysis));
        let weak = ui.visuals().weak_text_color();
        let head = if snap.depth > 0 {
            format!("{} {} · {:.1} Mn/s", self.t(Key::Depth), snap.depth, snap.nps as f64 / 1e6)
        } else {
            "…".to_string()
        };
        ui.label(RichText::new(head).size(12.0).color(weak));
        let white = pos.side_to_move == Color::White;
        let mut play = None;
        for line in &snap.lines {
            let score = match line.score {
                Score::Cp(cp) => {
                    let cp = if white { cp } else { -cp };
                    format!("{:+.2}", f64::from(cp) / 100.0)
                }
                Score::Mate(m) => {
                    let m = if white { m } else { -m };
                    if m >= 0 { format!("M{m}") } else { format!("-M{}", -m) }
                }
            };
            // The line's first moves in notation.
            let mut p = pos.clone();
            let mut words = Vec::new();
            let mut first = None;
            for uci in line.pv.iter().take(8) {
                let Some(m) = crate::uci::parse_uci_move(&p, uci) else { break };
                first.get_or_insert(m);
                let text = san::to_san(&p, m);
                let mover_white = p.side_to_move == Color::White;
                words.push(if self.settings.figurines { san::figurine(&text, mover_white) } else { text });
                p.make_move(m);
            }
            // Win, draw and loss from White's side, when asked for.
            let wdl = line.wdl.filter(|_| self.settings.show_wdl).map(|[w, d, l]| {
                let (w, l) = if white { (w, l) } else { (l, w) };
                format!("{}·{}·{}", (w + 5) / 10, (d + 5) / 10, (l + 5) / 10)
            });
            let row = ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                ui.add_sized([46.0, 18.0], egui::Label::new(RichText::new(score).strong().monospace()));
                if let Some(wdl) = &wdl {
                    ui.label(RichText::new(wdl).size(11.0).color(ui.visuals().weak_text_color()));
                }
                ui.add(egui::Label::new(words.join(" ")).sense(egui::Sense::click()))
            });
            if row.inner.clicked() && self.editor.is_none() {
                play = first;
            }
        }
        ui.add_space(8.0);
        if let Some(m) = play
            && self.legal_here().contains(&m)
        {
            self.play_here(m);
        }
    }

    /// Setting up a position: the pieces to put down, the side to move, and what to do
    /// with the position once set.
    fn editor_panel(&mut self, ui: &mut Ui) {
        let lang = self.lang;
        let t = |k| tr(lang, k);
        let ctx = ui.ctx().clone();
        icons::section(ui, t(Key::EditPosition));
        let Some(brush) = self.editor.as_ref().map(|e| e.brush) else { return };
        let mut chosen = None;
        for black in [false, true] {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                for pt in [PieceType::King, PieceType::Queen, PieceType::Rook, PieceType::Bishop, PieceType::Knight, PieceType::Pawn] {
                    let piece = Piece::new(pt, if black { Color::Black } else { Color::White });
                    let tex = self.pieces.texture(&ctx, piece, 28.0);
                    let image = egui::Image::new(egui::load::SizedTexture::new(tex, Vec2::splat(28.0)));
                    if ui.add(egui::Button::image(image).selected(brush == Some(piece))).clicked() {
                        chosen = Some(Some(piece));
                    }
                }
            });
        }
        if icons::option(ui, brush.is_none(), t(Key::Eraser)).clicked() {
            chosen = Some(None);
        }
        let Some(e) = self.editor.as_mut() else { return };
        if let Some(c) = chosen {
            e.brush = c;
        }
        icons::section(ui, t(Key::SideToMove));
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            if icons::choice(ui, e.white_to_move, t(Key::White)).clicked() {
                e.white_to_move = true;
            }
            if icons::choice(ui, !e.white_to_move, t(Key::Black)).clicked() {
                e.white_to_move = false;
            }
        });
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if ui.button(t(Key::ClearBoard)).clicked() {
                e.clear();
            }
            if ui.button(t(Key::StartPosition)).clicked() {
                let start = crate::position::Position::from_fen(crate::play::game::STARTPOS).expect("the initial position");
                *e = Editor { brush: e.brush, ..Editor::from_position(&start) };
            }
        });
        let fen = e.fen();
        let playable = GameState::from_fen(&fen).is_some();
        ui.add_space(10.0);
        ui.vertical_centered(|ui| {
            if ui.add_enabled(playable, egui::Button::new(t(Key::Done))).clicked()
                && let Some(g) = GameState::from_fen(&fen)
            {
                self.start_free(g);
                return;
            }
            if ui.add_enabled(playable, egui::Button::new(t(Key::PlayFromHere))).clicked()
                && let Some(g) = GameState::from_fen(&fen)
            {
                self.start_from(g);
                return;
            }
            if !playable {
                ui.label(RichText::new(t(Key::ImpossiblePosition)).size(12.0).color(ui.visuals().weak_text_color()));
            }
            if ui.button(t(Key::Cancel)).clicked() {
                self.back_to_game();
            }
        });
    }

    /// Each side's accuracy and its count of inaccuracies, mistakes and blunders.
    fn review_summary(&self, ui: &mut Ui, r: &crate::play::review::Report) {
        use crate::play::review::Judgment;
        icons::section(ui, self.t(Key::Accuracy));
        for (index, side) in [(0, Color::White), (1, Color::Black)] {
            let who = if side == self.session.human { self.t(Key::You) } else { self.t(Key::Gaia) };
            ui.horizontal(|ui| {
                ui.label(RichText::new(who).strong());
                if let Some(a) = r.accuracy[index] {
                    ui.label(RichText::new(format!("{a:.0} %")).strong());
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    for (j, count) in [Judgment::Blunder, Judgment::Mistake, Judgment::Inaccuracy]
                        .into_iter()
                        .zip([r.counts[index][2], r.counts[index][1], r.counts[index][0]])
                    {
                        let text = format!("{count}{}", j.symbol());
                        let colour = if count > 0 { judgment_colour(j) } else { ui.visuals().weak_text_color() };
                        ui.label(RichText::new(text).color(colour));
                    }
                });
            });
        }
        ui.add_space(6.0);
    }

    /// Starts the review of the finished game, the moves folded out to show it.
    pub(crate) fn review(&mut self) {
        self.session.start_review();
        self.settings.show_moves = true;
        self.banner_closed = true;
    }

    /// The move that led to the position shown, and what the review says of it.
    fn reviewed_move(&self) -> Option<(usize, crate::play::review::MoveReview)> {
        let report = self.session.review.as_ref()?;
        let plies = self.viewing.unwrap_or(self.session.game.moves.len());
        let index = plies.checked_sub(1)?;
        report.moves.get(index).map(|m| (index, *m))
    }

    /// Steps through the game while it is reviewed: back and forth, first, last.
    fn review_step(&mut self, step: i32) {
        if self.explore.is_some() {
            for _ in 0..step.unsigned_abs().min(1000) {
                if step < 0 {
                    if self.explore.as_ref().is_some_and(|g| g.moves.is_empty()) {
                        break;
                    }
                    self.undo();
                } else {
                    if self.explore_redo.is_empty() {
                        break;
                    }
                    self.redo();
                }
            }
            return;
        }
        let total = self.session.game.moves.len() as i32;
        let now = self.viewing.map_or(total, |v| v as i32);
        let next = (now + step).clamp(0, total);
        self.viewing = (next != total).then_some(next as usize);
        self.reset_picking();
    }

    fn keyboard(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        let (pasted, copied, cut) = ctx.input(|i| {
            let mut pasted = None;
            let (mut copied, mut cut) = (false, false);
            for e in &i.events {
                match e {
                    egui::Event::Paste(t) => pasted = Some(t.clone()),
                    egui::Event::Copy => copied = true,
                    egui::Event::Cut => cut = true,
                    _ => {}
                }
            }
            (pasted, copied, cut)
        });
        if let Some(text) = pasted {
            self.paste(&text);
        }
        let shift = ctx.input(|i| i.modifiers.shift);
        if copied || cut {
            if shift {
                self.copy_pgn(ctx);
            } else {
                self.copy_fen(ctx);
            }
        }
        let pressed = |key: K| ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, key));
        let command = |key: K| ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, key));
        let command_shift = |key: K| {
            ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND | egui::Modifiers::SHIFT, key))
        };
        if command_shift(K::Z) || command(K::Y) {
            self.redo();
        }
        if command(K::Z) {
            self.undo();
        }
        if command(K::O) {
            self.open_pgn();
        }
        if command(K::S) {
            self.save_pgn();
        }
        if pressed(K::Escape) {
            if self.promotion.is_some() || self.selected.is_some() {
                self.reset_picking();
            } else {
                self.sheet = None;
                self.shortcuts = false;
            }
        }
        if self.sheet.is_some() {
            return;
        }
        if pressed(K::N) {
            self.sheet = Some(self.settings.setup);
        }
        if pressed(K::H) {
            self.hint();
        }
        if pressed(K::A) {
            self.toggle_analysis();
        }
        if pressed(K::F) {
            self.turned = !self.turned;
        }
        if pressed(K::V) {
            self.toggle_view();
        }
        if pressed(K::M) {
            self.settings.show_moves = !self.settings.show_moves;
        }
        if pressed(K::ArrowLeft) {
            self.review_step(-1);
        }
        if pressed(K::ArrowRight) {
            self.review_step(1);
        }
        if pressed(K::Home) {
            self.review_step(-10_000);
        }
        if pressed(K::End) {
            self.review_step(10_000);
            self.viewing = None;
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::SHIFT, K::Slash)) || pressed(K::Questionmark) {
            self.shortcuts = !self.shortcuts;
        }
    }

    // ---------------------------------------------------------------- picking

    /// The game on the board: the one explored by hand, or the one against Gaia.
    fn board_game(&self) -> &GameState {
        self.explore.as_ref().unwrap_or(&self.session.game)
    }

    /// The side whose pieces the pointer may move, if any.
    fn mover(&self) -> Option<Color> {
        match (self.mode, &self.explore) {
            (Mode::Edit, _) => None,
            (_, Some(g)) => g.outcome.is_none().then_some(g.pos.side_to_move),
            (Mode::Game, None) => {
                if self.session.humans_turn() && self.viewing.is_none() {
                    Some(self.session.human)
                } else if self.analyzer.is_some() && self.session.end().is_some() {
                    // In analysis of a finished game, a move starts a variation.
                    let (pos, _) = self.session.position_at(self.shown_plies());
                    pos.has_legal_moves().then_some(pos.side_to_move)
                } else {
                    None
                }
            }
            (Mode::Free, None) => None,
        }
    }

    /// The plies of the game against Gaia shown on the board.
    fn shown_plies(&self) -> usize {
        self.viewing.unwrap_or(self.session.game.moves.len())
    }

    /// The legal moves where the pointer acts: the explored game's, or the shown moment's
    /// of a finished game in analysis, or the game's.
    fn legal_here(&self) -> Vec<Move> {
        if let Some(g) = &self.explore {
            return g.legal.clone();
        }
        if self.viewing.is_some() || self.session.end().is_some() {
            let plies = self.shown_plies();
            let mut g = GameState::from_fen(&self.session.game.start_fen).expect("parsed once");
            for &m in &self.session.game.moves[..plies] {
                g.play(m);
            }
            return g.legal;
        }
        self.session.game.legal.clone()
    }

    fn own_piece(&self, square: usize) -> bool {
        let (pos, _) = self.shown_position();
        let p = pos.board[square];
        p != Piece::NONE && self.mover() == Some(p.color())
    }

    /// The position on the board, with the move that led to it.
    fn shown_position(&self) -> (crate::position::Position, Option<Move>) {
        match &self.explore {
            Some(g) => (g.pos.clone(), g.moves.last().copied()),
            None => match self.viewing {
                Some(plies) => self.session.position_at(plies),
                None => (self.session.game.pos.clone(), self.session.game.moves.last().copied()),
            },
        }
    }

    /// Plays a move where the pointer acts: in the explored game, in a new variation from
    /// the shown moment of a finished game, or against Gaia.
    fn play_here(&mut self, m: Move) {
        if self.explore.is_none() && (self.session.end().is_some() || self.viewing.is_some()) {
            // A variation from the moment shown: the game up to there, then the move.
            let plies = self.shown_plies();
            let mut g = GameState::from_fen(&self.session.game.start_fen).expect("parsed once");
            for &played in &self.session.game.moves[..plies] {
                g.play(played);
            }
            self.explore = Some(g);
            self.explore_redo.clear();
        }
        if self.explore.is_some() {
            if self.explore_play(m) {
                self.explore_redo.clear();
            }
            return;
        }
        self.session.play(m);
    }

    /// Analysis is allowed everywhere, a game in progress included: it then follows the
    /// game, Gaia playing on. A variation is tried by hand only once the game is over.
    fn analysis_allowed(&self) -> bool {
        true
    }

    fn toggle_analysis(&mut self) {
        if self.analyzer.is_some() {
            self.analyzer = None;
            self.analysed.clear();
            // A variation tried from a finished game ends with the analysis.
            if self.mode == Mode::Game {
                self.explore = None;
            }
            return;
        }
        if !self.analysis_allowed() {
            return;
        }
        let options = Self::engine_options(&self.settings);
        match Analyzer::spawn(&options, self.settings.analysis_lines, self.settings.show_wdl) {
            Ok(a) => {
                self.analyzer = Some(a);
                self.settings.show_moves = true;
                self.banner_closed = true;
            }
            Err(e) => self.say(e.to_string()),
        }
    }

    /// The position the analysis should be looking at: its start and moves.
    fn analysis_target(&self) -> Option<(String, Vec<String>)> {
        if let Some(e) = &self.editor {
            let fen = e.fen();
            return GameState::from_fen(&fen).map(|_| (fen, Vec::new()));
        }
        let (start, moves): (&str, &[Move]) = match &self.explore {
            Some(g) => (&g.start_fen, &g.moves),
            None => (&self.session.game.start_fen, &self.session.game.moves[..self.shown_plies()]),
        };
        Some((start.to_string(), moves.iter().map(|m| m.to_uci()).collect()))
    }

    /// Hands the analysing engine the position on the board when it has changed.
    fn drive_analysis(&mut self) {
        if self.analyzer.is_none() {
            return;
        }
        if !self.analysis_allowed() {
            self.analyzer = None;
            return;
        }
        let Some((fen, moves)) = self.analysis_target() else {
            return;
        };
        let key = format!("{fen} {}", moves.join(" "));
        if key != self.analysed {
            self.analysed = key;
            if let Some(a) = self.analyzer.as_mut() {
                a.analyse(&fen, &moves);
            }
        }
        let options = Self::engine_options(&self.settings);
        let (lines, wdl) = (self.settings.analysis_lines, self.settings.show_wdl);
        if let Some(a) = self.analyzer.as_mut() {
            a.set_options(&options, lines, wdl);
        }
    }

    pub(crate) fn start_free_for_shot(&mut self, fen: &str) {
        if let Some(g) = GameState::from_fen(fen) {
            self.start_free(g);
        }
    }

    pub(crate) fn start_editor_for_shot(&mut self) {
        self.start_editor();
    }

    pub(crate) fn toggle_analysis_for_shot(&mut self) {
        self.toggle_analysis();
    }

    /// Free play from `game`: both sides by hand.
    fn start_free(&mut self, game: GameState) {
        self.mode = Mode::Free;
        self.explore = Some(game);
        self.explore_redo.clear();
        self.editor = None;
        self.viewing = None;
        self.banner_closed = true;
        self.reset_picking();
    }

    /// The game that free play or the editor starts from: the moment shown of a finished
    /// game, the position explored, or the initial position while a game is in progress.
    fn base_for_free(&self) -> GameState {
        if let Some(g) = &self.explore {
            return GameState::from_fen(&g.pos.to_fen()).unwrap_or_else(GameState::new);
        }
        if self.session.end().is_some() {
            let (pos, _) = self.session.position_at(self.shown_plies());
            return GameState::from_fen(&pos.to_fen()).unwrap_or_else(GameState::new);
        }
        GameState::new()
    }

    fn start_editor(&mut self) {
        let base = self.base_for_free();
        self.editor = Some(Editor::from_position(&base.pos));
        self.mode = Mode::Edit;
        self.settings.show_moves = true;
        self.explore = None;
        self.viewing = None;
        self.banner_closed = true;
        self.reset_picking();
    }

    /// Back from free play or the editor to the game against Gaia.
    fn back_to_game(&mut self) {
        self.mode = Mode::Game;
        self.explore = None;
        self.editor = None;
        self.reset_picking();
        if !self.analysis_allowed() {
            self.analyzer = None;
        }
    }

    /// The legal moves from `from` whose piece lands on `to` (for castling, the king's
    /// square or the rook's).
    fn moves_between(&self, from: usize, to: usize) -> Vec<Move> {
        self.legal_here()
            .into_iter()
            .filter(|m| {
                m.from_sq().0 as usize == from
                    && (m.lands_on().0 as usize == to
                        || (m.move_type() == MT_CASTLING && m.to_sq().0 as usize == to))
            })
            .collect()
    }

    fn targets(&self, from: usize) -> Vec<usize> {
        let mut out: Vec<usize> = self
            .legal_here()
            .iter()
            .filter(|m| m.from_sq().0 as usize == from)
            .map(|m| m.lands_on().0 as usize)
            .collect();
        out.dedup();
        out
    }

    /// Plays from→to if it is legal; a promotion asks for its piece first. True when the
    /// move is played or waiting for its piece.
    fn try_move(&mut self, from: usize, to: usize) -> bool {
        let moves = self.moves_between(from, to);
        let Some(&first) = moves.first() else {
            return false;
        };
        self.selected = None;
        if moves.iter().any(|m| m.move_type() == MT_PROMOTION) {
            self.promotion = Some((from, to));
            return true;
        }
        self.play_here(first);
        true
    }

    fn on_gestures(&mut self, g: super::board::Gestures) {
        if let Some(e) = self.editor.as_mut() {
            if let Some(square) = g.drag_started
                && e.board[square] != Piece::NONE
            {
                self.lifted = Some(square);
            }
            // A piece put down knocks, a piece taken off makes no sound.
            let mut put = None;
            if let Some(target) = g.drag_ended
                && let Some(from) = self.lifted.take()
            {
                if let Some(to) = target {
                    put = Some((e.board[from], e.board[to] != Piece::NONE));
                }
                e.carry(from, target);
            }
            if let Some(square) = g.clicked {
                let before = e.board[square];
                e.click(square);
                if e.board[square] != Piece::NONE {
                    put = Some((e.board[square], before != Piece::NONE));
                }
            }
            if let Some((piece, taken)) = put {
                self.note_piece(piece, taken);
            }
            return;
        }
        if let Some(square) = g.drag_started
            && self.own_piece(square)
        {
            self.selected = Some(square);
            self.lifted = Some(square);
        }
        if let Some(target) = g.drag_ended {
            if let Some(from) = self.lifted.take()
                && let Some(to) = target
                && to != from
            {
                let played = self.try_move(from, to);
                self.board2d.dropped = played && self.promotion.is_none();
                self.board3d.dropped = self.board2d.dropped;
            }
        }
        if let Some(square) = g.clicked {
            if let Some(from) = self.selected
                && self.try_move(from, square)
            {
                return;
            }
            self.selected = (self.own_piece(square) && self.selected != Some(square)).then_some(square);
        }
    }

    // ---------------------------------------------------------------- drawing

    fn scene(&self) -> Scene {
        if let Some(e) = &self.editor {
            let arrows = crate::position::Position::from_fen(&e.fen())
                .ok()
                .filter(|_| GameState::from_fen(&e.fen()).is_some())
                .map(|pos| self.analysis_arrows(&pos))
                .unwrap_or_default();
            return Scene {
                pieces: e.board,
                last_move: None,
                check: None,
                selected: None,
                targets: Vec::new(),
                hint: None,
                best: None,
                arrows,
                lifted: self.lifted,
                flipped: self.flipped(),
                interactive: true,
            };
        }
        let (pos, last) = self.shown_position();
        let live = self.viewing.is_none() && self.explore.is_none();
        let interactive = self.mover().is_some() && self.promotion.is_none();
        let selected = self.selected.filter(|_| interactive);
        Scene {
            pieces: pos.board,
            last_move: last.map(|m| (m.from_sq().0 as usize, m.lands_on().0 as usize)),
            check: check_square(&pos),
            targets: selected.map(|s| self.targets(s)).unwrap_or_default(),
            selected,
            hint: self
                .session
                .hint
                .filter(|_| live)
                .map(|m| (m.from_sq().0 as usize, m.lands_on().0 as usize)),
            best: self
                .reviewed_move()
                .filter(|_| self.explore.is_none() && self.settings.arrows)
                .and_then(|(_, m)| m.better)
                .map(|m| (m.from_sq().0 as usize, m.lands_on().0 as usize)),
            arrows: self.analysis_arrows(&pos),
            lifted: self.lifted.filter(|_| interactive),
            flipped: self.flipped(),
            interactive,
        }
    }

    /// The first move of each analysis line, as arrows.
    fn analysis_arrows(&self, pos: &crate::position::Position) -> Vec<(usize, usize, super::board::Rgba)> {
        let Some(a) = self.analyzer.as_ref().filter(|_| self.settings.arrows) else {
            return Vec::new();
        };
        a.snapshot()
            .lines
            .iter()
            .zip(super::board::colours::LINES)
            .filter_map(|(line, colour)| {
                let m = crate::uci::parse_uci_move(pos, line.pv.first()?)?;
                Some((m.from_sq().0 as usize, m.lands_on().0 as usize, colour))
            })
            .collect()
    }

    /// Where a square's centre is on screen, as last drawn: for clicking it in a capture.
    pub(crate) fn square_on_screen(&self, square: usize) -> Option<egui::Pos2> {
        let rect = self.board_rect;
        if !rect.is_positive() {
            return None;
        }
        if self.settings.view3d && self.board3d.failed.is_none() {
            return self.board3d.square_on_screen(square, rect);
        }
        let sq = rect.width() / 8.0;
        let (file, rank) = (square % 8, square / 8);
        let (x, y) = if self.flipped() { (7 - file, rank) } else { (file, 7 - rank) };
        Some(rect.min + Vec2::new((x as f32 + 0.5) * sq, (y as f32 + 0.5) * sq))
    }

    /// The icons in the window's corner: nothing behind them, faint until the pointer
    /// comes to them.
    fn toolbar(&mut self, ctx: &egui::Context) {
        let mut menu = None;
        // Over the moves when they are out: the panel's ink, not the picture's.
        let ink = if self.settings.show_moves { self.theme_ink(ctx) } else { self.ink(ctx) };
        egui::Area::new(egui::Id::new("toolbar"))
            .anchor(Align2::RIGHT_TOP, [-MARGIN, MARGIN])
            .order(egui::Order::Middle)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    let lang = self.lang;
                    let tip = move |key: Key, shortcut: &str| format!("{} ({shortcut})", tr(lang, key));
                    let button = |ui: &mut Ui, icon, tip: &str, enabled| {
                        icons::button_inked(ui, icon, tip, enabled, ink)
                    };
                    if button(ui, Icon::New, &tip(Key::NewGame, "N"), true).clicked() {
                        self.sheet = Some(self.settings.setup);
                    }
                    let can_undo = !self.session.game.moves.is_empty();
                    if button(ui, Icon::Undo, &tip(Key::Undo, "Ctrl+Z"), can_undo).clicked() {
                        self.undo();
                    }
                    let can_redo = self.session.can_redo();
                    if button(ui, Icon::Redo, &tip(Key::Redo, "Ctrl+Shift+Z"), can_redo).clicked() {
                        self.redo();
                    }
                    let can_hint = self.session.humans_turn() && self.mode == Mode::Game && self.explore.is_none();
                    if button(ui, Icon::Hint, &tip(Key::Hint, "H"), can_hint).clicked() {
                        self.hint();
                    }
                    let can_analyse = self.analysis_allowed();
                    let analysing = self.analyzer.is_some();
                    let analysis_ink = if analysing {
                        icons::Ink { rest: ink.hover, hover: ink.hover }
                    } else {
                        ink
                    };
                    if icons::button_inked(ui, Icon::Analysis, &tip(Key::Analysis, "A"), can_analyse, analysis_ink)
                        .clicked()
                    {
                        self.toggle_analysis();
                    }
                    if button(ui, Icon::Flip, &tip(Key::Flip, "F"), true).clicked() {
                        self.turned = !self.turned;
                    }
                    // The view it goes to.
                    let (icon, key) = if self.settings.view3d {
                        (Icon::Grid, Key::View2d)
                    } else {
                        (Icon::Cube, Key::View3d)
                    };
                    if button(ui, icon, &tip(key, "V"), true).clicked() {
                        self.toggle_view();
                    }
                    menu = Some(button(ui, Icon::Menu, self.t(Key::More), true));
                });
            });
        if let Some(response) = menu {
            egui::Popup::menu(&response).show(|ui| self.menu(ui, ctx));
        }
    }

    /// A setting on a slider, its name before it; a double click puts it back.
    fn slider(
        &mut self,
        ui: &mut Ui,
        key: Key,
        field: fn(&mut Settings) -> &mut f32,
        range: std::ops::RangeInclusive<f32>,
        neutral: f32,
    ) {
        let label = self.t(key);
        ui.horizontal(|ui| {
            ui.add_space(24.0);
            ui.add_sized([96.0, 20.0], egui::Label::new(label).truncate());
            ui.spacing_mut().slider_width = 110.0;
            let value = field(&mut self.settings);
            let response = ui.add(egui::Slider::new(value, range).show_value(false));
            if response.double_clicked() {
                *field(&mut self.settings) = neutral;
            }
        });
    }

    /// Whether the 3D picture fills the window behind the icons, and the ink that reads
    /// on it: the studio's backdrop is dark but for the high key one.
    fn full_bleed(&self) -> bool {
        // The studio is behind the board in both views: the 3D picture fills the window,
        // and the flat board stands on the studio's backdrop.
        true
    }

    fn ink(&self, ctx: &egui::Context) -> icons::Ink {
        if self.full_bleed() {
            if STUDIOS[self.settings.studio.min(STUDIOS.len() - 1)].id == "high_key" {
                icons::Ink::ON_LIGHT
            } else {
                icons::Ink::ON_DARK
            }
        } else {
            self.theme_ink(ctx)
        }
    }

    /// The window's own ink, over its plain ground.
    fn theme_ink(&self, ctx: &egui::Context) -> icons::Ink {
        let visuals = &ctx.global_style().visuals;
        icons::Ink {
            rest: visuals.weak_text_color(),
            hover: visuals.strong_text_color(),
        }
    }

    /// The handle at the right edge that folds the moves out, and in again: a chevron
    /// halfway down the window, against the moves when they are out.
    fn moves_handle(&mut self, ctx: &egui::Context) {
        let open = self.settings.show_moves;
        let screen = ctx.content_rect();
        // As far from the edge as the row of icons, or just off the moves.
        let x = match self.panel_left.filter(|_| open) {
            Some(left) => left - 4.0,
            None => screen.right() - MARGIN,
        };
        let ink = self.ink(ctx);
        let tip = format!("{} (M)", self.t(Key::Moves));
        let mut clicked = false;
        egui::Area::new(egui::Id::new("moves-handle"))
            .order(egui::Order::Middle)
            .pivot(Align2::RIGHT_CENTER)
            .fixed_pos(egui::pos2(x, screen.center().y))
            .show(ctx, |ui| {
                let icon = if open { Icon::Next } else { Icon::Prev };
                clicked = icons::button_inked(ui, icon, &tip, true, ink).clicked();
            });
        if clicked {
            self.settings.show_moves = !open;
        }
    }

    fn menu(&mut self, ui: &mut Ui, ctx: &egui::Context) {
        ui.set_min_width(250.0);
        // Who is across the board.
        let level = self.session.level;
        let rating = crate::skill::rating_for(i32::from(level));
        let elo = if rating.elo > 0 { format!(" · ~{} Elo", rating.elo) } else { String::new() };
        ui.label(
            RichText::new(format!("{} · {} {level}{elo}", self.t(Key::Gaia), self.t(Key::Level))).weak(),
        );
        ui.separator();
        if menu_item(ui, self.t(Key::OpenPgn), "Ctrl+O") {
            self.open_pgn();
        }
        if menu_item(ui, self.t(Key::SavePgn), "Ctrl+S") {
            self.save_pgn();
        }
        if menu_item(ui, self.t(Key::CopyFen), "Ctrl+C") {
            self.copy_fen(ctx);
        }
        if menu_item(ui, self.t(Key::CopyPgn), "Ctrl+Shift+C") {
            self.copy_pgn(ctx);
        }
        ui.label(RichText::new(format!("{} · Ctrl+V", self.t(Key::Paste))).weak());
        ui.separator();
        let live = self.session.end().is_none();
        if ui.add_enabled(live, egui::Button::new(self.t(Key::OfferDraw))).clicked() {
            if !self.session.offer_draw() {
                self.say(self.t(Key::DrawDeclined));
            }
            self.banner_closed = false;
            ui.close();
        }
        if ui.add_enabled(live, egui::Button::new(self.t(Key::Resign))).clicked() {
            self.session.resign();
            self.banner_closed = false;
            ui.close();
        }
        if menu_item(ui, self.t(Key::FreePlay), "") {
            let base = self.base_for_free();
            self.start_free(base);
        }
        if menu_item(ui, self.t(Key::EditPosition), "") {
            self.start_editor();
        }
        let can_review = !live && self.session.review.is_none() && !self.session.reviewing();
        if ui.add_enabled(can_review, egui::Button::new(self.t(Key::ReviewGame))).clicked() {
            self.review();
            ui.close();
        }
        ui.separator();
        // Stays open while the sliders are moved and the options tried, until a click
        // outside it.
        let config = egui::containers::menu::MenuConfig::new()
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside);
        egui::containers::menu::SubMenuButton::new(self.t(Key::Appearance))
            .config(config)
            .ui(ui, |ui| self.appearance(ui, ctx));
        ui.menu_button(self.t(Key::Language), |ui| {
            ui.set_min_width(170.0);
            for lang in Lang::ALL {
                if icons::option(ui, self.lang == lang, lang.name()).clicked() {
                    self.lang = lang;
                    self.settings.lang = Some(lang);
                }
            }
        });
        if icons::option(ui, self.settings.sound, self.t(Key::Sound)).clicked() {
            self.settings.sound = !self.settings.sound;
        }
        let config = egui::containers::menu::MenuConfig::new()
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside);
        egui::containers::menu::SubMenuButton::new(self.t(Key::Analysis))
            .config(config.clone())
            .ui(ui, |ui| self.analysis_settings(ui));
        egui::containers::menu::SubMenuButton::new(self.t(Key::Engine))
            .config(config)
            .ui(ui, |ui| self.engine_settings(ui));
        if menu_item(ui, self.t(Key::Shortcuts), "?") {
            self.shortcuts = true;
        }
        if menu_item(ui, self.t(Key::About), "") {
            self.about = true;
        }
    }

    /// Who made it, under what licence, and whose work it is built with.
    fn about_window(&mut self, ctx: &egui::Context) {
        if !self.about {
            return;
        }
        let lang = self.lang;
        let t = |k| tr(lang, k);
        let mut close = false;
        let modal = egui::Modal::new(egui::Id::new("about")).frame(sheet_frame(ctx)).show(ctx, |ui| {
            ui.set_width(440.0);
            ui.label(RichText::new("GaiaChess").size(22.0).strong());
            ui.label(RichText::new(concat!("version ", env!("CARGO_PKG_VERSION"))).weak());
            let height = (ctx.content_rect().height() * 0.7).max(200.0);
            egui::ScrollArea::vertical().max_height(height).show(ui, |ui| {
                let link = |ui: &mut Ui, text: &str, url: &str| {
                    ui.hyperlink_to(text, url);
                };
                icons::section(ui, t(Key::Authors));
                ui.label("Jean-Fran\u{e7}ois Romang, David Rabel");
                icons::section(ui, t(Key::SourceCode));
                link(ui, "github.com/jromang/gaiachess", "https://github.com/jromang/gaiachess");
                icons::section(ui, t(Key::Licence));
                ui.label("© 2003-2026 Jean-Fran\u{e7}ois Romang, David Rabel");
                ui.label(t(Key::LicenceText));
                link(ui, "GNU GPL v3", "https://www.gnu.org/licenses/gpl-3.0.html");
                icons::section(ui, t(Key::Pieces3d));
                ui.label("Staunton-Pieces, clarkerubber (MIT)");
                link(
                    ui,
                    "github.com/clarkerubber/Staunton-Pieces",
                    "https://github.com/clarkerubber/Staunton-Pieces",
                );
                icons::section(ui, t(Key::Rendering));
                ui.label(t(Key::RenderingText));
                link(ui, "github.com/sobotka/AgX", "https://github.com/sobotka/AgX");
                icons::section(ui, t(Key::Pieces2d));
                ui.label("Colin M.L. Burnett, « cburnett » (GPL v2+)");
                icons::section(ui, t(Key::Openings));
                ui.label(t(Key::OpeningsText));
                link(
                    ui,
                    "github.com/lichess-org/chess-openings",
                    "https://github.com/lichess-org/chess-openings",
                );
                icons::section(ui, t(Key::Tablebases));
                ui.label("Syzygy — Pyrrhic: basil, Jon Dart, Andrew Grant (MIT)");
            });
            ui.add_space(8.0);
            ui.vertical_centered(|ui| {
                if ui.button(t(Key::Close)).clicked() {
                    close = true;
                }
            });
        });
        if close || modal.should_close() {
            self.about = false;
        }
    }

    /// The analysis' lines and threads.
    fn analysis_settings(&mut self, ui: &mut Ui) {
        ui.set_min_width(240.0);
        icons::section(ui, self.t(Key::Lines));
        ui.horizontal(|ui| {
            ui.add_space(18.0);
            ui.spacing_mut().item_spacing.x = 2.0;
            for n in 1..=5 {
                if icons::choice(ui, self.settings.analysis_lines == n, &n.to_string()).clicked() {
                    self.settings.analysis_lines = n;
                }
            }
        });
        ui.add_space(4.0);
        if icons::option(ui, self.settings.arrows, self.t(Key::Arrows)).clicked() {
            self.settings.arrows = !self.settings.arrows;
        }
        if icons::option(ui, self.settings.show_wdl, self.t(Key::ShowWdl)).clicked() {
            self.settings.show_wdl = !self.settings.show_wdl;
        }
    }

    /// The engine's options, sober: memory, threads, pondering, tablebases.
    fn engine_settings(&mut self, ui: &mut Ui) {
        ui.set_min_width(300.0);
        icons::section(ui, self.t(Key::Memory));
        ui.horizontal(|ui| {
            ui.add_space(18.0);
            ui.spacing_mut().item_spacing.x = 2.0;
            for mb in [64usize, 256, 1024, 4096] {
                let label = if mb >= 1024 { format!("{} Go", mb / 1024) } else { format!("{mb} Mo") };
                if icons::choice(ui, self.settings.hash_mb == mb, &label).clicked() {
                    self.settings.hash_mb = mb;
                }
            }
        });
        icons::section(ui, self.t(Key::Threads));
        let most = analysis::default_threads();
        let mut threads = match self.settings.analysis_threads {
            0 => most,
            n => n.min(most),
        };
        ui.horizontal(|ui| {
            ui.add_space(24.0);
            ui.spacing_mut().slider_width = 170.0;
            if ui.add(egui::Slider::new(&mut threads, 1..=most)).changed() {
                self.settings.analysis_threads = if threads == most { 0 } else { threads };
            }
        });
        ui.add_space(4.0);
        if icons::option(ui, self.settings.ponder, self.t(Key::PonderOpt)).clicked() {
            self.settings.ponder = !self.settings.ponder;
        }
        icons::section(ui, self.t(Key::Tablebases));
        let none = self.t(Key::NoneSet);
        let choose = self.t(Key::Choose);
        for (name, path) in [("Syzygy", &mut self.settings.syzygy), ("Nalimov", &mut self.settings.nalimov)] {
            ui.horizontal(|ui| {
                ui.add_space(24.0);
                ui.add_sized([60.0, 18.0], egui::Label::new(name));
                let shown = if path.is_empty() { none.to_string() } else { path.clone() };
                ui.add(egui::Label::new(RichText::new(shown).weak().size(12.0)).truncate())
                    .on_hover_text(path.as_str());
            });
            ui.horizontal(|ui| {
                ui.add_space(84.0);
                if ui.button(choose).clicked()
                    && let Some(dir) = rfd::FileDialog::new().pick_folder()
                {
                    *path = dir.display().to_string();
                }
                if !path.is_empty() && ui.button("×").clicked() {
                    path.clear();
                }
            });
        }
        if icons::option(ui, self.settings.online_tb, self.t(Key::OnlineTb)).clicked() {
            self.settings.online_tb = !self.settings.online_tb;
        }
        ui.add_space(6.0);
        if ui.button(self.t(Key::ClearHash)).clicked() {
            self.session.clear_hash();
            if let Some(a) = self.analyzer.as_mut() {
                a.clear_hash();
            }
        }
    }

    fn appearance(&mut self, ui: &mut Ui, ctx: &egui::Context) {
        ui.set_min_width(240.0);
        icons::section(ui, self.t(Key::Lighting));
        for i in 0..STUDIOS.len() {
            if icons::option(ui, self.settings.studio == i, self.t(studio_name(i))).clicked() {
                self.settings.studio = i;
            }
        }
        ui.add_space(4.0);
        self.slider(ui, Key::Brightness, |s| &mut s.brightness, -2.0..=2.0, 0.0);
        self.slider(ui, Key::Ambient, |s| &mut s.ambient, 0.0..=3.0, 1.0);
        icons::section(ui, self.t(Key::Quality));
        for (i, (key, _)) in QUALITIES.iter().enumerate() {
            if icons::option(ui, self.settings.quality == i, self.t(*key)).clicked() {
                self.settings.quality = i;
            }
        }
        #[cfg(feature = "studio-optix")]
        {
            icons::section(ui, self.t(Key::RenderEngine));
            for (i, key) in RENDERERS.iter().enumerate() {
                if icons::option(ui, self.settings.renderer == i, self.t(*key)).clicked() {
                    self.settings.renderer = i;
                }
            }
            if let Some(note) = self.board3d.backend_note() {
                ui.label(egui::RichText::new(note).small().weak());
            }
        }
        icons::section(ui, self.t(Key::Palette));
        for (i, key) in [Key::PaletteWood, Key::PaletteGreen, Key::PaletteGrey]
            .into_iter()
            .enumerate()
        {
            if icons::option(ui, self.settings.palette == i, self.t(key)).clicked() {
                self.settings.palette = i;
            }
        }
        icons::section(ui, self.t(Key::Theme));
        for (theme, key) in [
            (Theme::System, Key::ThemeSystem),
            (Theme::Light, Key::ThemeLight),
            (Theme::Dark, Key::ThemeDark),
        ] {
            if icons::option(ui, self.settings.theme == theme, self.t(key)).clicked() {
                self.settings.theme = theme;
                self.apply_theme(ctx);
            }
        }
        icons::section(ui, self.t(Key::Moves));
        if icons::option(ui, self.settings.figurines, self.t(Key::Figurines)).clicked() {
            self.settings.figurines = !self.settings.figurines;
        }
    }

    /// The moves, folded out at the side: the list, the steps through it, and while an
    /// earlier position is shown, the way back and the way on from there.
    fn moves_panel(&mut self, ui: &mut Ui) {
        if self.mode == Mode::Edit {
            ui.add_space(icons::SIZE + 8.0);
            if self.analyzer.is_some() {
                self.analysis_block(ui);
            }
            self.editor_panel(ui);
            return;
        }
        let exploring = self.explore.is_some();
        let shown = self.board_game();
        let sans = san::san_list(shown);
        let start = crate::position::Position::from_fen(&shown.start_fen).ok();
        let start_black = start.as_ref().is_some_and(|p| p.side_to_move == Color::Black);
        let first_number = start.as_ref().map_or(1, |p| p.game_ply() / 2 + 1) as usize;
        let current = if exploring { sans.len() } else { self.viewing.unwrap_or(sans.len()) };
        let mut clicked = None;
        // The pieces drawn in the moves, at the size of the text.
        let ctx = ui.ctx().clone();
        let figurines = self.settings.figurines;
        // The pieces drawn in the ink that reads on the panel, whoever played them.
        let dark = ui.visuals().dark_mode;
        let icon = ui.text_style_height(&egui::TextStyle::Body) + 4.0;
        let pieces: Vec<egui::TextureId> = (0..12u8)
            .map(|i| self.pieces.texture(&ctx, Piece(i), icon))
            .collect();
        // Under the row of icons, which the panel lies beneath.
        ui.add_space(icons::SIZE + 8.0);
        if self.analyzer.is_some() {
            self.analysis_block(ui);
        }
        let report = if exploring { None } else { self.session.review.clone() };
        if let Some(r) = &report {
            self.review_summary(ui, r);
        }
        // Room kept below the list: the curve, the steps, and while an earlier position is
        // shown, the way back and the way on.
        let graph = if report.is_some() { 64.0 } else { 0.0 };
        let back = if self.viewing.is_some() || exploring || self.mode == Mode::Free { 64.0 } else { 0.0 };
        let height = (ui.available_height() - 70.0 - graph - back).max(80.0);
        egui::ScrollArea::vertical()
            .max_height(height)
            .auto_shrink([false, false])
            .stick_to_bottom(self.viewing.is_none())
            .show(ui, |ui| {
                egui::Grid::new("moves")
                    .num_columns(3)
                    .spacing([6.0, 2.0])
                    .min_col_width(24.0)
                    .show(ui, |ui| {
                        let offset = usize::from(start_black);
                        let rows = (sans.len() + offset).div_ceil(2);
                        for row in 0..rows {
                            ui.label(RichText::new(format!("{}.", first_number + row)).weak());
                            for col in 0..2 {
                                let index = (row * 2 + col).checked_sub(offset);
                                match index.filter(|&i| i < sans.len()) {
                                    Some(i) => {
                                        let here = current == i + 1;
                                        let judged = report.as_ref().and_then(|r| r.moves.get(i));
                                        let button = move_button(
                                            &sans[i],
                                            dark,
                                            here,
                                            figurines.then_some((&pieces[..], icon)),
                                            judged.and_then(|m| m.judgment),
                                            judged.is_some_and(|m| m.key),
                                        );
                                        if ui.add(button).clicked() {
                                            clicked = Some(i + 1);
                                        }
                                    }
                                    None => {
                                        ui.label(if index.is_none() { "…" } else { "" });
                                    }
                                }
                            }
                            ui.end_row();
                        }
                    });
            });
        if let Some(plies) = clicked {
            if let Some(g) = self.explore.as_mut() {
                // Back to that move of the variation; what follows can be played again.
                while g.moves.len() > plies {
                    let m = *g.moves.last().expect("longer than plies");
                    g.take_back(1);
                    self.explore_redo.push(m);
                }
            } else {
                self.viewing = (plies != sans.len()).then_some(plies);
            }
            self.reset_picking();
        }
        if let Some(r) = &report
            && let Some(plies) = chances_graph(ui, r, current)
        {
            self.viewing = (plies != sans.len()).then_some(plies);
            self.reset_picking();
        }
        ui.add_space(10.0);
        // The steps through the game, centred under the list, in a firmer ink than the
        // icons at rest.
        let strong = ui.visuals().strong_text_color();
        let ink = icons::Ink {
            rest: strong.gamma_multiply(0.8),
            hover: strong,
        };
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            let row = 4.0 * icons::SIZE + 3.0 * 4.0;
            ui.add_space(((ui.available_width() - row) / 2.0).max(0.0));
            let any = !sans.is_empty();
            let (back, on) = if exploring {
                (any, !self.explore_redo.is_empty())
            } else {
                (any && self.viewing != Some(0), self.viewing.is_some())
            };
            if icons::button_inked(ui, Icon::First, "Home", back, ink).clicked() {
                self.review_step(-10_000);
            }
            if icons::button_inked(ui, Icon::Prev, "←", back, ink).clicked() {
                self.review_step(-1);
            }
            if icons::button_inked(ui, Icon::Next, "→", on, ink).clicked() {
                self.review_step(1);
            }
            if icons::button_inked(ui, Icon::Last, "End", on, ink).clicked() {
                self.review_step(10_000);
            }
        });
        if exploring || self.mode == Mode::Free {
            ui.add_space(4.0);
            ui.vertical_centered(|ui| {
                if self.mode == Mode::Free && ui.button(self.t(Key::PlayFromHere)).clicked() {
                    let game = self.board_game();
                    let fen = game.pos.to_fen();
                    if let Some(g) = GameState::from_fen(&fen) {
                        self.start_from(g);
                    }
                    return;
                }
                if ui.button(self.t(Key::BackToGame)).clicked() {
                    self.back_to_game();
                }
            });
            return;
        }
        if let Some(plies) = self.viewing {
            ui.add_space(4.0);
            ui.vertical_centered(|ui| {
                if ui.button(self.t(Key::BackToGame)).clicked() {
                    self.viewing = None;
                }
                if ui.button(self.t(Key::ResumeHere)).clicked() {
                    self.session.resume_from(plies);
                    self.viewing = None;
                    self.banner_closed = false;
                    self.reset_picking();
                }
            });
        }
    }

    fn status(&self) -> String {
        if let Some((text, at)) = &self.toast
            && at.elapsed() < TOAST
        {
            return text.clone();
        }
        if self.mode == Mode::Edit {
            return String::new();
        }
        if let Some(g) = &self.explore {
            // Free play and variations: how the position stands, nothing of the game.
            return match g.outcome {
                Some(crate::play::game::Outcome::Checkmate(winner)) => {
                    let side = if winner == Color::White { Key::White } else { Key::Black };
                    format!("{} · {}", self.t(side), self.t(Key::ByCheckmate))
                }
                Some(_) => self.t(Key::DrawResult).to_string(),
                None if g.pos.in_check() => self.t(Key::Check).to_string(),
                None => String::new(),
            };
        }
        let s = &self.session;
        if s.reviewing() {
            return format!("{} · {:.0} %", self.t(Key::Analysing), s.review_progress() * 100.0);
        }
        if let Some((index, m)) = self.reviewed_move()
            && let Some(j) = m.judgment
        {
            // The move that brought this position, judged, and what was better.
            let sans = san::san_list(&s.game);
            let mut text = format!("{}{}", sans[index], j.symbol());
            if let Some(better) = m.better {
                let (before, _) = s.position_at(index);
                let san = san::to_san(&before, better);
                let shown = if self.settings.figurines {
                    san::figurine(&san, m.mover == Color::White)
                } else {
                    san
                };
                text = format!("{text} · {} {shown}", self.t(Key::BestMove));
            }
            return text;
        }
        if let Some(plies) = self.viewing {
            return format!("{} · {}/{}", self.t(Key::Reviewing), plies, s.game.moves.len());
        }
        if let Some(end) = s.end() {
            return self.result_text(end).0;
        }
        if s.engine_thinking() {
            return match s.nps() {
                Some(nps) => format!("{} {:.1} Mn/s", self.t(Key::Thinking), f64::from(nps) / 1e6),
                None => self.t(Key::Thinking).to_string(),
            };
        }
        if s.humans_turn() && s.game.pos.in_check() {
            return self.t(Key::Check).to_string();
        }
        // The player's own turn needs no saying.
        String::new()
    }

    /// The result and how it came about.
    fn result_text(&self, end: End) -> (String, &'static str) {
        let head = match end.winner() {
            Some(c) if c == self.session.human => self.t(Key::YouWin),
            Some(_) => self.t(Key::YouLose),
            None => self.t(Key::DrawResult),
        };
        let how = match end {
            End::Checkmate(_) => Key::ByCheckmate,
            End::Stalemate => Key::ByStalemate,
            End::Rule => Key::ByRule,
            End::Flag(_) => Key::OnTime,
            End::Resigned(_) => Key::ByResignation,
            End::Agreed => Key::ByAgreement,
        };
        (head.to_string(), self.t(how))
    }

    fn board(&mut self, ui: &mut Ui, host: &mut dyn GlHost) {
        let area = ui.max_rect();
        let avail = area.size();
        // The flat board: a square, with room above for the icons and below for a word.
        let band = MARGIN + icons::SIZE + 8.0;
        let size = (avail.x - 2.0 * band).min(avail.y - 2.0 * band).max(160.0).floor();
        let square = egui::Rect::from_center_size(area.center(), Vec2::splat(size));
        let scene = self.scene();
        let palette = PALETTES[self.settings.palette.min(PALETTES.len() - 1)];
        let mut gestures = None;
        let mut board_rect = square;
        if self.settings.view3d {
            // The picture fills the window: the studio is the background.
            ui.scope_builder(egui::UiBuilder::new().max_rect(area), |ui| {
                let lighting = lighting_of(self.settings.studio, self.settings.brightness, self.settings.ambient);
                self.board3d.target_samples = QUALITIES[self.settings.quality.min(QUALITIES.len() - 1)].1;
                self.board3d.backend = crate::studio::board3d::renderer::Backend::ALL
                    [self.settings.renderer.min(crate::studio::board3d::renderer::Backend::ALL.len() - 1)];
                gestures = self.board3d.show(ui, host, &scene, lighting, area);
            });
            if gestures.is_some() {
                board_rect = area;
            }
        }
        if gestures.is_none() {
            self.paint_backdrop(ui, area);
            ui.scope_builder(egui::UiBuilder::new().max_rect(square), |ui| {
                gestures = Some(self.board2d.show(ui, &scene, palette, &mut self.pieces, size));
            });
        }
        self.board_rect = board_rect;
        if let Some(g) = gestures {
            self.on_gestures(g);
        }
        if self.settings.view3d
            && let Some(why) = &self.board3d.failed
        {
            let why = format!("{} : {why}", self.t(Key::No3d));
            ui.painter().text(
                area.left_bottom() + Vec2::new(12.0, -24.0),
                Align2::LEFT_TOP,
                why,
                egui::FontId::proportional(12.0),
                ui.visuals().weak_text_color(),
            );
        }
        // The words and the clocks sit at the window's edges in both views.
        self.margins(ui, area);
        self.promotion_picker(ui.ctx(), board_rect);
        self.end_banner(ui.ctx(), board_rect);
    }

    /// The studio's backdrop behind the flat board: its colours from the top of the picture
    /// to the bottom, brighter or darker with the brightness setting as the picture is.
    fn paint_backdrop(&self, ui: &Ui, area: egui::Rect) {
        let studio = &STUDIOS[self.settings.studio.min(STUDIOS.len() - 1)];
        // An exposure in stops scales linear light; on sRGB values, roughly its 1/2.2th power.
        let gain = (self.settings.brightness / 2.2).exp2();
        let colour = |c: [u8; 3]| {
            let f = |v: u8| (f32::from(v) * gain).round().clamp(0.0, 255.0) as u8;
            Color32::from_rgb(f(c[0]), f(c[1]), f(c[2]))
        };
        let [top, middle, bottom] = studio.ground.map(colour);
        let mut mesh = egui::Mesh::default();
        let (l, r) = (area.left(), area.right());
        let ys = [area.top(), area.center().y, area.bottom()];
        for (y, c) in ys.into_iter().zip([top, middle, bottom]) {
            mesh.colored_vertex(egui::pos2(l, y), c);
            mesh.colored_vertex(egui::pos2(r, y), c);
        }
        for band in 0..2u32 {
            let i = band * 2;
            mesh.add_triangle(i, i + 1, i + 2);
            mesh.add_triangle(i + 1, i + 3, i + 2);
        }
        ui.painter().add(egui::Shape::mesh(mesh));
    }

    /// What is written round the board, faintly: a word when one is needed, under it;
    /// the clocks, when there are any, at its corners on the side of each player.
    fn margins(&self, ui: &Ui, board: egui::Rect) {
        let painter = ui.painter();
        let full = self.full_bleed();
        let ink = self.ink(ui.ctx());
        let (weak, strong) = (ink.rest, ink.hover);
        // In 3D the words sit inside the picture, at its edges.
        let (below, top_right, bottom_right) = if full {
            (
                board.center_bottom() - Vec2::new(0.0, MARGIN + 14.0),
                board.right_top() + Vec2::new(-MARGIN, MARGIN + icons::SIZE + 12.0),
                board.right_bottom() - Vec2::new(MARGIN, MARGIN),
            )
        } else {
            (
                board.center_bottom() + Vec2::new(0.0, 12.0),
                board.right_top() - Vec2::new(0.0, 8.0),
                board.right_bottom() + Vec2::new(0.0, 8.0),
            )
        };
        // Over the picture each word sits on a plate of darker glass, and reads in a light
        // ink whatever the studio; beside the flat board it needs none.
        let (weak, strong) = if full {
            (Color32::from_gray(205), Color32::WHITE)
        } else {
            (weak, strong)
        };
        let write = |pos: egui::Pos2, align: Align2, text: String, font: egui::FontId, colour: Color32| {
            if full {
                let galley = painter.layout_no_wrap(text, font, colour);
                let rect = align.anchor_size(pos, galley.size());
                painter.rect_filled(rect.expand2(Vec2::new(10.0, 5.0)), 8.0, Color32::from_black_alpha(120));
                painter.galley(rect.min, galley, colour);
            } else {
                painter.text(pos, align, text, font, colour);
            }
        };
        self.eval_bar(&painter, board);
        let status = self.status();
        if !status.is_empty() {
            let align = if full { Align2::CENTER_BOTTOM } else { Align2::CENTER_TOP };
            write(below, align, status, egui::FontId::proportional(14.0), weak);
        }
        let s = &self.session;
        if s.clocks.enabled() && self.mode == Mode::Game && self.explore.is_none() {
            let (top, bottom) = if self.flipped() {
                (Color::White, Color::Black)
            } else {
                (Color::Black, Color::White)
            };
            let (top_align, bottom_align) = if full {
                (Align2::RIGHT_TOP, Align2::RIGHT_BOTTOM)
            } else {
                (Align2::RIGHT_BOTTOM, Align2::RIGHT_TOP)
            };
            for (side, pos, align) in [(top, top_right, top_align), (bottom, bottom_right, bottom_align)] {
                let running = s.end().is_none() && s.game.pos.side_to_move == side;
                let low = s.clocks.remaining_ms(side) < 20_000;
                let colour = if running && low {
                    Color32::from_rgb(235, 95, 80)
                } else if running {
                    strong
                } else {
                    weak
                };
                write(pos, align, s.clocks.display(side), egui::FontId::monospace(18.0), colour);
            }
        }
    }

    /// White's chances by the analysis' best line, as a thin bar along the window's left
    /// edge: White's share from the bottom (from the top when Black is at the bottom).
    fn eval_bar(&self, painter: &egui::Painter, area: egui::Rect) {
        let Some(a) = &self.analyzer else { return };
        let snap = a.snapshot();
        let (Some(line), Some(pos)) = (snap.lines.first(), self.analysed_position()) else { return };
        let white = pos.side_to_move == Color::White;
        let chance = match line.score {
            Score::Cp(cp) => crate::play::review::win_percent(if white { cp } else { -cp }),
            Score::Mate(m) => {
                if (m > 0) == white { 100.0 } else { 0.0 }
            }
        } as f32;
        let height = area.height() * 0.6;
        let bar = egui::Rect::from_min_size(
            egui::pos2(area.left() + MARGIN, area.center().y - height / 2.0),
            Vec2::new(6.0, height),
        );
        painter.rect_filled(bar.expand(1.0), 4.0, Color32::from_black_alpha(90));
        painter.rect_filled(bar, 3.0, Color32::from_gray(40));
        let share = bar.height() * chance / 100.0;
        let white_part = if self.flipped() {
            egui::Rect::from_min_max(bar.min, egui::pos2(bar.max.x, bar.top() + share))
        } else {
            egui::Rect::from_min_max(egui::pos2(bar.min.x, bar.bottom() - share), bar.max)
        };
        painter.rect_filled(white_part, 3.0, Color32::from_gray(235));
    }

    fn promotion_picker(&mut self, ctx: &egui::Context, board: egui::Rect) {
        let Some((from, to)) = self.promotion else { return };
        let side = self.shown_position().0.side_to_move;
        let mut chosen = None;
        egui::Area::new(egui::Id::new("promotion"))
            .order(egui::Order::Foreground)
            .fixed_pos(board.center() - Vec2::new(150.0, 50.0))
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.label(self.t(Key::Promotion));
                    ui.horizontal(|ui| {
                        for pt in [PieceType::Queen, PieceType::Rook, PieceType::Bishop, PieceType::Knight] {
                            let tex = self.pieces.texture(ctx, Piece::new(pt, side), 56.0);
                            let image = egui::Image::new(egui::load::SizedTexture::new(tex, Vec2::splat(56.0)));
                            if ui.add(egui::Button::image(image)).clicked() {
                                chosen = Some(pt);
                            }
                        }
                    });
                });
            });
        if let Some(pt) = chosen {
            let m = Move::new_promotion(Square(from as u8), Square(to as u8), pt);
            if self.legal_here().contains(&m) {
                self.play_here(m);
            }
            self.promotion = None;
        }
    }

    fn end_banner(&mut self, ctx: &egui::Context, board: egui::Rect) {
        let Some(end) = self.session.end() else { return };
        if self.banner_closed || self.viewing.is_some() || self.mode != Mode::Game || self.explore.is_some() {
            return;
        }
        let (head, how) = self.result_text(end);
        let mut action = None;
        let mut review = false;
        egui::Area::new(egui::Id::new("end"))
            .order(egui::Order::Foreground)
            .pivot(Align2::CENTER_CENTER)
            .fixed_pos(board.center())
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style())
                    .inner_margin(Margin::same(18))
                    .show(ui, |ui| {
                        ui.vertical_centered(|ui| {
                            ui.label(RichText::new(head).size(24.0).strong());
                            ui.label(how);
                            ui.add_space(10.0);
                            ui.horizontal(|ui| {
                                if ui.button(RichText::new(self.t(Key::Rematch)).size(15.0)).clicked() {
                                    action = Some(true);
                                }
                                if ui.button(RichText::new(self.t(Key::Review)).size(15.0)).clicked() {
                                    action = Some(false);
                                }
                                if ui.button(RichText::new(self.t(Key::ReviewGame)).size(15.0)).clicked() {
                                    review = true;
                                }
                            });
                        });
                    });
            });
        match action {
            Some(true) => self.start(self.settings.setup),
            Some(false) => self.banner_closed = true,
            None => {}
        }
        if review {
            self.review();
        }
    }

    fn new_game_sheet(&mut self, ctx: &egui::Context) {
        let Some(mut setup) = self.sheet else { return };
        let mut play = false;
        let mut cancel = false;
        let lang = self.lang;
        let t = |k| tr(lang, k);
        let modal = egui::Modal::new(egui::Id::new("new-game")).frame(sheet_frame(ctx)).show(ctx, |ui| {
            ui.set_width(400.0);
            ui.spacing_mut().item_spacing.y = 8.0;
            ui.spacing_mut().slider_width = 400.0;
            ui.label(RichText::new(t(Key::NewGame)).size(20.0).strong());
            ui.add_space(6.0);
            icons::section(ui, t(Key::Colour));
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                for (value, key) in [(Some(true), Key::White), (None, Key::Random), (Some(false), Key::Black)] {
                    if icons::choice(ui, setup.white == value, t(key)).clicked() {
                        setup.white = value;
                    }
                }
            });
            ui.add_space(4.0);
            icons::section(ui, t(Key::Level));
            ui.add(egui::Slider::new(&mut setup.level, 1..=MAX_LEVEL).show_value(false));
            let rating = crate::skill::rating_for(i32::from(setup.level));
            let elo = if rating.elo > 0 {
                format!(" · ~{} Elo", rating.elo)
            } else {
                String::new()
            };
            ui.label(format!("{} · {}{elo}", setup.level, t(band(setup.level))));
            ui.add_space(4.0);
            icons::section(ui, t(Key::TimeControl));
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                for (i, control) in CONTROLS.iter().enumerate() {
                    let label = match control {
                        None => t(Key::NoClock).to_string(),
                        Some((base, inc)) => format!("{}+{inc}", base / 60),
                    };
                    if icons::choice(ui, setup.control == i, &label).clicked() {
                        setup.control = i;
                    }
                }
            });
            ui.add_space(12.0);
            ui.allocate_ui_with_layout(
                Vec2::new(ui.available_width(), 34.0),
                Layout::right_to_left(Align::Center),
                |ui| {
                    let button = egui::Button::new(RichText::new(t(Key::Play)).size(16.0).strong())
                        .min_size(Vec2::new(120.0, 32.0));
                    if ui.add(button).clicked() {
                        play = true;
                    }
                    if ui.button(t(Key::Cancel)).clicked() {
                        cancel = true;
                    }
                },
            );
        });
        if ctx.input(|i| i.key_pressed(K::Enter)) {
            play = true;
        }
        if play {
            self.sheet = None;
            self.start(setup);
        } else if cancel || modal.should_close() {
            self.sheet = None;
        } else {
            self.sheet = Some(setup);
        }
    }

    fn shortcuts_window(&mut self, ctx: &egui::Context) {
        if !self.shortcuts {
            return;
        }
        let lang = self.lang;
        let t = |k| tr(lang, k);
        let mut open = true;
        let modal = egui::Modal::new(egui::Id::new("shortcuts")).frame(sheet_frame(ctx)).show(ctx, |ui| {
                ui.label(RichText::new(t(Key::Shortcuts)).size(18.0).strong());
                ui.add_space(6.0);
                egui::Grid::new("keys").num_columns(2).spacing([24.0, 4.0]).show(ui, |ui| {
                    for (key, what) in [
                        ("N", t(Key::NewGame)),
                        ("Ctrl+Z", t(Key::Undo)),
                        ("Ctrl+Shift+Z", t(Key::Redo)),
                        ("H", t(Key::Hint)),
                        ("F", t(Key::Flip)),
                        ("V", "3D / 2D"),
                        ("M", t(Key::Moves)),
                        ("Ctrl+O", t(Key::OpenPgn)),
                        ("Ctrl+S", t(Key::SavePgn)),
                        ("Ctrl+C", t(Key::CopyFen)),
                        ("Ctrl+Shift+C", t(Key::CopyPgn)),
                        ("Ctrl+V", t(Key::Paste)),
                    ] {
                        ui.label(RichText::new(key).monospace());
                        ui.label(what);
                        ui.end_row();
                    }
                });
                ui.add_space(6.0);
                ui.label(t(Key::KeysNav));
                ui.label(t(Key::KeysView3d));
                ui.add_space(6.0);
                if ui.button(t(Key::Close)).clicked() {
                    open = false;
                }
            });
        self.shortcuts = open && !modal.should_close();
    }
}

impl StudioApp {
    /// One frame of the window, whatever hosts it.
    pub fn frame_ui(&mut self, ui: &mut Ui, host: &mut dyn GlHost) {
        let ctx = ui.ctx().clone();
        // Free play and the editor leave the game against Gaia where it was: its clocks
        // and its engine wait.
        if self.mode == Mode::Game && self.session.tick() {
            self.reset_picking();
            self.selected = None;
        }
        let options = Self::engine_options(&self.settings);
        self.session.configure(&options);
        self.session.variety_book = true;
        self.drive_analysis();
        self.keyboard(&ctx);
        self.listen();

        let ground = ui.visuals().panel_fill;
        let margin = MARGIN as i8;
        let panel = egui::Panel::right("moves")
            .resizable(false)
            .exact_size(296.0)
            .show_separator_line(false)
            .frame(egui::Frame::NONE.fill(ground).inner_margin(Margin {
                left: margin,
                right: margin,
                top: margin,
                bottom: margin,
            }))
            .show_animated_inside(ui, self.settings.show_moves, |ui| self.moves_panel(ui));
        self.panel_left = panel.map(|p| p.response.rect.left());
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(ground))
            .show_inside(ui, |ui| self.board(ui, host));
        self.toolbar(&ctx);
        self.moves_handle(&ctx);
        self.sound_out(&ctx);

        self.new_game_sheet(&ctx);
        self.shortcuts_window(&ctx);
        self.about_window(&ctx);

        // The clocks and the engine move on their own: a frame now and then while they do.
        let s = &self.session;
        if s.engine_thinking() || s.hint_pending() || s.reviewing() || (s.clocks.enabled() && s.end().is_none()) {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
        if self.toast.as_ref().is_some_and(|(_, at)| at.elapsed() < TOAST) {
            ctx.request_repaint_after(Duration::from_millis(250));
        }
        if self.analyzer.is_some() {
            ctx.request_repaint_after(Duration::from_millis(200));
        }
    }
}

impl eframe::App for StudioApp {
    fn ui(&mut self, ui: &mut Ui, frame: &mut eframe::Frame) {
        self.frame_ui(ui, frame);
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, SETTINGS_KEY, &self.settings);
        eframe::set_value(storage, GAME_KEY, &self.session.saved());
    }

    fn on_exit(&mut self, _gl: Option<&glow::Context>) {
        // The analysing engine is told to leave with the window.
        self.analyzer = None;
        // The renderer gives its GL objects back while the context still exists.
        self.board3d = Board3dView::default();
    }
}

/// The colour of a judgment's symbol: amber, orange, red.
fn judgment_colour(j: crate::play::review::Judgment) -> Color32 {
    use crate::play::review::Judgment;
    match j {
        Judgment::Inaccuracy => Color32::from_rgb(214, 170, 40),
        Judgment::Mistake => Color32::from_rgb(226, 120, 40),
        Judgment::Blunder => Color32::from_rgb(214, 60, 50),
    }
}

/// A move of the list: with its pieces drawn when `figurines` gives their pictures (the
/// piece that moves before the rest, the piece a pawn becomes after it; white pieces on a
/// dark panel, black ones on a light), its judgment's symbol after it in colour, in bold
/// when it is a moment that decided the game.
fn move_button<'a>(
    san: &'a str,
    dark: bool,
    selected: bool,
    figurines: Option<(&[egui::TextureId], f32)>,
    judgment: Option<crate::play::review::Judgment>,
    key: bool,
) -> egui::Button<'a> {
    let text = |t: &'a str| {
        let rich = RichText::new(t);
        if key { rich.strong() } else { rich }
    };
    let mut atoms = egui::Atoms::default();
    match figurines {
        Some((icons, size)) => {
            let (lead, middle, promo, tail) = san::pieces_in(san);
            let image = |pt: PieceType| {
                let index = 2 * pt as usize + usize::from(!dark);
                egui::Image::new(egui::load::SizedTexture::new(icons[index], Vec2::splat(size)))
            };
            if let Some(pt) = lead {
                atoms.push_right(image(pt));
            }
            atoms.push_right(text(middle));
            if let Some(pt) = promo {
                atoms.push_right(image(pt));
                if !tail.is_empty() {
                    atoms.push_right(text(tail));
                }
            }
        }
        None => atoms.push_right(text(san)),
    }
    if let Some(j) = judgment {
        atoms.push_right(RichText::new(j.symbol()).strong().color(judgment_colour(j)));
    }
    egui::Button::selectable(selected, atoms).gap(1.0)
}

/// White's chances along the game, as a thin line over a faint middle, the moment shown
/// marked, the decisive moments dotted in the colour of their mistake. A click goes to that
/// moment of the game.
fn chances_graph(ui: &mut Ui, report: &crate::play::review::Report, current: usize) -> Option<usize> {
    let size = Vec2::new(ui.available_width(), 56.0);
    let (rect, response) = ui.allocate_exact_size(size, egui::Sense::click());
    let painter = ui.painter_at(rect);
    let v = ui.visuals();
    let n = report.white_chances.len().max(2) - 1;
    let at = |i: usize, chance: f64| {
        egui::pos2(
            rect.left() + rect.width() * i as f32 / n as f32,
            rect.bottom() - rect.height() * (chance as f32 / 100.0),
        )
    };
    painter.line_segment(
        [egui::pos2(rect.left(), rect.center().y), egui::pos2(rect.right(), rect.center().y)],
        egui::Stroke::new(1.0_f32, v.weak_text_color().gamma_multiply(0.4)),
    );
    let points: Vec<egui::Pos2> = report.white_chances.iter().enumerate().map(|(i, &c)| at(i, c)).collect();
    painter.add(egui::Shape::line(points, egui::Stroke::new(1.5_f32, v.text_color())));
    for (i, m) in report.moves.iter().enumerate() {
        if let (true, Some(j)) = (m.key, m.judgment) {
            painter.circle_filled(at(i + 1, report.white_chances[i + 1]), 3.0, judgment_colour(j));
        }
    }
    let x = rect.left() + rect.width() * current.min(n) as f32 / n as f32;
    painter.line_segment(
        [egui::pos2(x, rect.top()), egui::pos2(x, rect.bottom())],
        egui::Stroke::new(1.0_f32, v.strong_text_color().gamma_multiply(0.7)),
    );
    let pointer = response.interact_pointer_pos().filter(|_| response.clicked())?;
    let t = ((pointer.x - rect.left()) / rect.width()).clamp(0.0, 1.0);
    Some((t * n as f32).round() as usize)
}

fn menu_item(ui: &mut Ui, label: &str, key: &str) -> bool {
    let clicked = ui
        .add(egui::Button::new(label).shortcut_text(key))
        .clicked();
    if clicked {
        ui.close();
    }
    clicked
}

/// The frame of the windows that come over the board: the popup's, with room inside.
fn sheet_frame(ctx: &egui::Context) -> egui::Frame {
    egui::Frame::popup(&ctx.global_style())
        .inner_margin(Margin::same(22))
        .corner_radius(CornerRadius::same(12))
}

/// Sober: no fill behind buttons, menus and choices, only their text darkening under the
/// pointer; a choice made is marked by a faint grey, not a colour.
fn style(ctx: &egui::Context) {
    ctx.all_styles_mut(|style| {
        style.spacing.button_padding = Vec2::new(8.0, 4.0);
        style.spacing.item_spacing = Vec2::new(8.0, 6.0);
        let v = &mut style.visuals;
        let strong = v.strong_text_color();
        for w in [&mut v.widgets.inactive, &mut v.widgets.hovered, &mut v.widgets.active] {
            w.corner_radius = CornerRadius::same(6);
            w.weak_bg_fill = Color32::TRANSPARENT;
            w.bg_stroke = egui::Stroke::NONE;
            w.expansion = 0.0;
        }
        v.widgets.hovered.fg_stroke.color = strong;
        v.widgets.active.fg_stroke.color = strong;
        v.selection.bg_fill = v.weak_text_color().gamma_multiply(0.18);
        v.selection.stroke.color = strong;
        v.window_stroke = egui::Stroke::NONE;
        v.popup_shadow = egui::Shadow {
            offset: [0, 4],
            blur: 16,
            spread: 0,
            color: Color32::from_black_alpha(40),
        };
        v.window_shadow = v.popup_shadow;
    });
}
