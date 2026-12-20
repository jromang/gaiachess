//! GaiaChess — a UCI chess engine targeting AMD Zen 4 (AVX2/AVX-512).

// With the interface compiled in, the Windows build is linked as a GUI-subsystem
// program: no console is created behind the board, and none flashes past on the way to
// it. The engine is handed the launcher's console back in `win_console`, which must
// therefore run before a single byte is printed.
#![cfg_attr(all(windows, windowed), windows_subsystem = "windows")]

use bpaf::{Bpaf, Parser};
#[cfg(play_ui)]
use std::time::Duration;

// Every module lives in the library, so that the WebAssembly build can put the
// interface and the search in two separate modules built from the same source.
use gaiachess::*;

#[derive(Debug, Clone, Bpaf)]
#[bpaf(
    options("gaiachess"),
    version,
    footer(
        "Examples:\n  gaiachess                          Play, or speak UCI if something asks\n  gaiachess --no-gui                 Speak UCI at once, never open the interface\n  gaiachess bench                    Single run, deterministic node count\n  gaiachess bench --stats             5 runs with median, CI, outliers\n  gaiachess bench --stats -n 10 -v   10 runs with per-position breakdown\n  gaiachess perft -d 7               Perft divide depth 7\n  gaiachess info                     Show build configuration"
    )
)]
enum Cmd {
    /// Run perft divide
    #[bpaf(command)]
    Perft {
        /// Search depth
        #[bpaf(short, long, fallback(5u32), display_fallback)]
        depth: u32,
        /// FEN position (use quotes for multi-word FEN)
        #[bpaf(positional("FEN"), optional)]
        fen: Option<String>,
    },

    /// Run benchmark suite (27 positions, default depth 16)
    #[bpaf(command)]
    Bench {
        /// Search depth (default: 16)
        #[bpaf(short, long)]
        depth: Option<i32>,
        /// Statistical mode: N runs with median, CI, outlier detection
        #[bpaf(short, long)]
        stats: bool,
        /// Number of measured runs in stats mode (min 3, +1 warmup)
        #[bpaf(short('n'), long, fallback(5u32), display_fallback)]
        runs: u32,
        /// Show per-position NPS and CV% breakdown
        #[bpaf(short, long)]
        verbose: bool,
        /// Search each position with a pool of N threads (default 1).
        /// Above 1 the node count stops being reproducible; the measure is the NPS.
        #[bpaf(short('T'), long)]
        threads: Option<usize>,
    },

    /// Re-score an existing corpus with this engine, keeping its positions and results
    #[cfg(feature = "datagen")]
    #[bpaf(command)]
    Relabel {
        /// Corpus to read (viriformat .vf)
        #[bpaf(short('i'), long, argument("PATH"))]
        input: std::path::PathBuf,
        /// Output corpus (viriformat .vf): the same games, white-relative evaluations
        #[bpaf(short('o'), long, argument("PATH"))]
        output: std::path::PathBuf,
        /// Soft node budget per position; hard cap = 100x
        #[bpaf(short('N'), long, fallback(5000u64), display_fallback)]
        nodes: u64,
        /// Worker threads (0 = all cores)
        #[bpaf(short('t'), long, fallback(0usize), display_fallback)]
        threads: usize,
        /// Stop after this many positions (0 = the whole file)
        #[bpaf(short('n'), long, fallback(0u64), display_fallback)]
        max_positions: u64,
    },

    /// Generate NNUE training data
    #[cfg(feature = "datagen")]
    #[bpaf(command)]
    Datagen {
        /// Worker threads (0 = all cores)
        #[bpaf(short('t'), long, fallback(0usize), display_fallback)]
        threads: usize,
        /// Target positions to generate
        #[bpaf(short('n'), long, fallback(1_000_000u64), display_fallback)]
        positions: u64,
        /// Search depth per move
        #[bpaf(short, long, fallback(8i32), display_fallback)]
        depth: i32,
        /// Soft node budget per move (0 = fixed depth); hard cap = 100x
        #[bpaf(short('N'), long, fallback(0u64), display_fallback)]
        nodes: u64,
        /// Percentage of games started from a random DFRC position (0-100)
        #[bpaf(long, fallback(0u32), display_fallback)]
        dfrc: u32,
        /// RNG seed (default: from the clock); re-running with it replays the run
        #[bpaf(long)]
        seed: Option<u64>,
        /// Append to existing output without asking (for unattended runs)
        #[bpaf(short('y'), long)]
        yes: bool,
        /// Output base filename
        #[bpaf(short, long, fallback("data/gen0".to_string()), display_fallback)]
        output: String,
        /// Opening book path (EPD format)
        #[bpaf(short, long)]
        book: Option<String>,
        /// Syzygy tablebase path (enables TB adjudication)
        #[bpaf(short('s'), long)]
        syzygy: Option<String>,
    },

    /// Deterministic single-thread search with stats/tree export (for treescope)
    #[cfg(any(feature = "stats", feature = "tree"))]
    #[bpaf(command)]
    Dump {
        /// Search depth
        #[bpaf(short, long, fallback(14i32), display_fallback)]
        depth: i32,
        /// Node cap (0 = none; takes precedence over --depth)
        #[bpaf(short, long, fallback(0u64), display_fallback)]
        nodes: u64,
        /// Hash size in MB
        #[bpaf(long, fallback(64usize), display_fallback)]
        tt_mb: usize,
        /// Write stats JSON to this path ("-" = stdout)
        #[bpaf(short, long, fallback(String::new()))]
        stats: String,
        /// Write GTREE binary tree dump to this path (requires --features tree)
        #[bpaf(short, long, fallback(String::new()))]
        tree: String,
        /// Skip recording subtrees with remaining depth below this value
        #[bpaf(long, fallback(0i32), display_fallback)]
        min_record_depth: i32,
        /// Record per-move records inside quiescence nodes
        #[bpaf(long)]
        qs_moves: bool,
        /// Tree buffer cap in MB (recording stops beyond this, search continues)
        #[bpaf(long, fallback(512usize), display_fallback)]
        max_mb: usize,
        /// UCI moves to apply after the FEN
        #[bpaf(short, long, fallback(String::new()))]
        moves: String,
        /// Syzygy tablebase path: probe the tables in the tree during the dump, as a game would
        #[bpaf(long)]
        syzygy: Option<String>,
        /// Accepted for older command lines: GaiaTB is now loaded by default
        #[bpaf(long)]
        gaiatb: bool,
        /// Do not load the embedded 3+4 piece DTM tables (GaiaTB), which the UCI loop loads
        /// at the first `isready` or `go`
        #[bpaf(long)]
        no_gaiatb: bool,
        /// Nalimov tablebase paths, as with `setoption name NalimovPath`
        #[bpaf(long)]
        nalimov: Option<String>,
        /// Nalimov cache size in MiB, as with `setoption name NalimovCache` (1-1024)
        #[bpaf(long)]
        nalimov_cache: Option<u32>,
        /// Chess960 mode, as with UCI_Chess960: castling in king-takes-rook notation
        #[bpaf(long)]
        chess960: bool,
        /// FEN position or "startpos" (use quotes for multi-word FEN)
        #[bpaf(positional("FEN"))]
        fen: String,
    },

    /// Dump threat feature indices for a FEN (parity testing with the trainer)
    #[bpaf(command)]
    Threats {
        /// FEN position (use quotes for multi-word FEN)
        #[bpaf(positional("FEN"))]
        fen: String,
    },

    /// Reorder the feature transformer so the sparse L1 skips more of it (evaluation unchanged)
    #[bpaf(command)]
    Ftperm {
        /// Network to reorder (.bin)
        #[bpaf(short('i'), long, argument("PATH"))]
        input: std::path::PathBuf,
        /// Where to write the reordered network
        #[bpaf(short('o'), long, argument("PATH"))]
        output: std::path::PathBuf,
        /// Positions to learn from, one FEN or EPD per line; each is sampled with its children
        #[bpaf(short('e'), long, argument("PATH"))]
        epd: std::path::PathBuf,
        /// At most this many positions of the file, evenly spread (0 = all)
        #[bpaf(short('n'), long, fallback(0usize), display_fallback)]
        positions: usize,
        /// At most this many passes of pair swaps
        #[bpaf(long, fallback(200usize), display_fallback)]
        passes: usize,
        /// Threads for the search of the order (0 = all cores)
        #[bpaf(short('t'), long, fallback(0usize), display_fallback)]
        threads: usize,
    },

    /// Evaluation throughput: every legal move of each position played and evaluated
    #[bpaf(command)]
    Evalbench {
        /// Positions, one FEN or EPD per line
        #[bpaf(short('e'), long, argument("PATH"))]
        epd: std::path::PathBuf,
        /// Passes over the file
        #[bpaf(short('r'), long, fallback(3usize), display_fallback)]
        rounds: usize,
    },

    /// Display build configuration
    #[bpaf(command)]
    Info,

    /// Start the pixel-art graphical interface
    #[cfg(feature = "gui")]
    #[bpaf(command)]
    Gui {
        /// Render one frame to a PNG without opening a window (development aid)
        #[bpaf(long, argument("PATH"))]
        shot: Option<String>,
        /// Screen to capture: menu, about, game or gamemenu
        #[bpaf(long, argument("NAME"), fallback("game".to_string()))]
        shot_scene: String,
        /// Moves to play before a headless capture, in UCI notation
        #[bpaf(long, argument("MOVES"), fallback(String::new()))]
        shot_moves: String,
        /// Squares to click before a headless capture, e.g. "e2 e4"
        #[bpaf(long, argument("SQUARES"), fallback(String::new()))]
        shot_clicks: String,
        /// Square to leave the mouse pointing at
        #[bpaf(long, argument("SQUARE"), fallback(String::new()))]
        shot_hover: String,
        /// Drag a piece and keep hold of it, e.g. "e2 e4"
        #[bpaf(long, argument("FROM TO"), fallback(String::new()))]
        shot_drag: String,
        /// Drag a piece and let go of it, e.g. "e2 e5"
        #[bpaf(long, argument("FROM TO"), fallback(String::new()))]
        shot_drop: String,
        /// A move to catch mid-flight in a headless capture
        #[bpaf(long, argument("MOVE"), fallback(String::new()))]
        shot_fly: String,
        /// Turn the board round at the end of a headless capture, as pressing F does
        #[bpaf(long)]
        shot_flip: bool,
        /// Engine moves to play against itself before a headless capture
        #[bpaf(long, argument("N"), fallback(0u32))]
        shot_selfplay: u32,
        /// Level the engine plays at, 1 to 20 (default: the one the menu opens on)
        #[bpaf(long, argument("N"), fallback(gaiachess::gui::DEFAULT_LEVEL))]
        level: u8,
        /// Logic steps to settle before a headless capture
        #[bpaf(long, argument("N"), fallback(30u32))]
        shot_ticks: u32,
        /// Colour scheme index for a headless capture
        #[bpaf(long, argument("N"), fallback(0usize))]
        shot_scheme: usize,
        /// Clock choice index for a headless capture
        #[bpaf(long, argument("N"), fallback(4usize))]
        shot_clock: usize,
        /// Language to draw a headless capture in: en, fr, es, de, it or pt
        #[bpaf(long, argument("TAG"), fallback("en".to_string()))]
        shot_lang: String,
    },

    /// Play Gaia in the terminal
    #[cfg(feature = "console")]
    #[bpaf(command)]
    Play {
        /// Gaia's level, 1 to 20
        #[bpaf(long, argument("N"), fallback(gaiachess::play::engine::MAX_LEVEL))]
        level: u8,
        /// Play Black
        #[bpaf(long)]
        black: bool,
    },

    /// Start the studio interface: a 3D board, or a 2D one
    #[cfg(feature = "gui-studio")]
    #[bpaf(command)]
    Studio {
        /// Draw the whole window to a PNG without opening one (development aid)
        #[bpaf(long, argument("PATH"))]
        shot: Option<String>,
        /// Draw only the 3D board to a PNG, at full quality
        #[bpaf(long, argument("PATH"))]
        shot_board: Option<String>,
        /// Draw the window icon's picture to a PNG (development aid)
        #[bpaf(long, argument("PATH"))]
        shot_icon: Option<String>,
        /// Position the game starts from, as a FEN
        #[bpaf(long, argument("FEN"), fallback(gaiachess::play::game::STARTPOS.to_string()))]
        shot_fen: String,
        /// Moves to play before the capture, in UCI notation
        #[bpaf(long, argument("MOVES"), fallback(String::new()))]
        shot_moves: String,
        /// Square to pick before the capture, its moves shown
        #[bpaf(long, argument("SQUARE"), fallback(String::new()))]
        shot_select: String,
        /// Capture the 2D board instead of the 3D one
        #[bpaf(long)]
        shot_2d: bool,
        /// Capture with the new game sheet open
        #[bpaf(long)]
        shot_sheet: bool,
        /// Ask for a hint before the capture
        #[bpaf(long)]
        shot_hint: bool,
        /// Resign before the capture, to show the end of a game
        #[bpaf(long)]
        shot_resign: bool,
        /// Play Black in the capture
        #[bpaf(long)]
        shot_black: bool,
        /// Gaia's level in the capture, 1 to 20
        #[bpaf(long, argument("N"), fallback(20u8))]
        shot_level: u8,
        /// Language of the capture: en, fr, es, de, it or pt
        #[bpaf(long, argument("TAG"), fallback("en".to_string()))]
        shot_lang: String,
        /// Dark theme for the capture
        #[bpaf(long)]
        shot_dark: bool,
        /// Width of the capture, in pixels
        #[bpaf(long, argument("N"), fallback(1180u32))]
        shot_width: u32,
        /// Height of the capture (the size of a board-only one), in pixels
        #[bpaf(long, argument("N"), fallback(820u32))]
        shot_height: u32,
        /// Samples per pixel of the 3D board in the capture
        #[bpaf(long, argument("N"), fallback(64i32))]
        shot_samples: i32,
        /// Lighting of the capture: studio, low_key, high_key, showroom, window, golden_hour, hall
        #[bpaf(long, argument("ID"), fallback("studio".to_string()))]
        shot_studio: String,
        /// Turn of the camera round the board, in radians (board-only capture)
        #[bpaf(long, argument("RAD"), fallback(0.0f32))]
        shot_yaw: f32,
        /// Who traces and denoises the board-only capture: gl, optix-denoise, optix-trace
        /// or optix (both); OptiX needs a build with the feature studio-optix
        #[bpaf(long, argument("NAME"), fallback("gl".to_string()))]
        shot_render: String,
        /// Frames to run at most before the capture
        #[bpaf(long, argument("N"), fallback(400u32))]
        shot_frames: u32,
        /// Squares to click before the capture, e.g. "e2 e4"
        #[bpaf(long, argument("SQUARES"), fallback(String::new()))]
        shot_clicks: String,
        /// A piece to drag from one square to another before the capture, e.g. "e2 e4"
        #[bpaf(long, argument("FROM TO"), fallback(String::new()))]
        shot_drag: String,
        /// Keep hold of the dragged piece for the capture
        #[bpaf(long)]
        shot_hold: bool,
        /// Fold the moves out at the side for the capture
        #[bpaf(long)]
        shot_moves_panel: bool,
        /// Clock of the capture: 0 none, 1 5+3, 2 10+5, 3 15+10, 4 30+0
        #[bpaf(long, argument("N"), fallback(0usize))]
        shot_control: usize,
        /// Capture with the about box open
        #[bpaf(long)]
        shot_about: bool,
        /// Capture a move halfway through being played out (3D)
        #[bpaf(long)]
        shot_midflight: bool,
        /// Free play from the position, for the capture
        #[bpaf(long)]
        shot_free: bool,
        /// The position editor, for the capture
        #[bpaf(long)]
        shot_edit: bool,
        /// Analysis on, for the capture
        #[bpaf(long)]
        shot_analysis: bool,
        /// Depth the analysis' first line reaches before the capture
        #[bpaf(long, argument("N"), fallback(14i32))]
        shot_analysis_depth: i32,
        /// Review the finished game before the capture
        #[bpaf(long)]
        shot_review: bool,
        /// Moment of the game shown in the capture, in plies from the start
        #[bpaf(long, argument("PLIES"))]
        shot_view: Option<usize>,
        /// Exposure of the 3D picture in the capture, in stops (-2 to 2)
        #[bpaf(long, argument("STOPS"), fallback(0.0f32))]
        shot_brightness: f32,
        /// Ambient light of the 3D picture in the capture (0 to 3, 1 as set)
        #[bpaf(long, argument("X"), fallback(1.0f32))]
        shot_ambient: f32,
    },

    /// Dump SPSA tunable parameters
    #[bpaf(command)]
    Spsa {
        /// Output as JSON instead of CSV
        #[bpaf(long)]
        json: bool,
    },

    /// Start UCI protocol (default when no subcommand is given)
    #[bpaf(hide)]
    // Only the interface reads what is inside; without it, the mode is still parsed so
    // that the same command line works, and then ignored.
    #[cfg_attr(not(play_ui), allow(dead_code))]
    Uci(#[bpaf(external(uci_mode))] UciMode),
}

#[derive(Debug, Clone)]
struct UciMode {
    /// Speak UCI at once, with no detection window and no interface.
    #[cfg_attr(not(play_ui), allow(dead_code))]
    no_gui: bool,
}

/// Parses the bare invocation. `switch` falls back to false and consumes nothing when
/// absent, so this stays the catch-all that a plain `gaiachess` lands on — and the flag
/// is accepted, and ignored, in a build without the interface, so one command line
/// works on both.
fn uci_mode() -> impl bpaf::Parser<UciMode> {
    bpaf::long("no-gui")
        .help("Speak UCI at once, without waiting to see whether to open the interface")
        .switch()
        .map(|no_gui| UciMode { no_gui })
}

/// How long a bare launch listens before deciding nobody is speaking the protocol.
///
/// Far more than a chess interface needs to say `uci` — it is the first thing they send
/// — and the wait is only ever paid in full by a player, who then gets the board.
#[cfg(play_ui)]
const PROBE_WINDOW: Duration = Duration::from_secs(2);

/// Whether a window can be opened at all.
///
/// Checked before the interface is started, never after: miniquad does not report this
/// failure, it panics, and a release build aborts on panic. The engine spends most of
/// its life under match managers on machines reached over SSH, where the difference
/// between "no window" and "no engine" is the whole match.
#[cfg(all(
    windowed,
    unix,
    not(any(target_os = "macos", target_os = "haiku"))
))]
fn display_available() -> bool {
    // An empty DISPLAY is how a script says "no display", so emptiness counts as absence.
    let set = |v| std::env::var_os(v).is_some_and(|d: std::ffi::OsString| !d.is_empty());
    set("DISPLAY") || set("WAYLAND_DISPLAY")
}

// Haiku sets no DISPLAY; the shim asks app_server itself, which is the only answer
// that is true over SSH as well as at the desk.
#[cfg(all(feature = "gui", target_os = "haiku"))]
fn display_available() -> bool {
    gui::haiku::display_available()
}

#[cfg(all(windowed, any(windows, target_os = "macos")))]
fn display_available() -> bool {
    true
}

/// Whether a bare launch has a way to play here: a window to open, or a terminal on
/// both ends for the console.
#[cfg(play_ui)]
fn can_play_here() -> bool {
    #[cfg(windowed)]
    if display_available() {
        return true;
    }
    #[cfg(feature = "console")]
    {
        use std::io::IsTerminal;
        if std::io::stdin().is_terminal() && std::io::stdout().is_terminal() {
            return true;
        }
    }
    false
}

/// Opens the interface this build has: the studio before the pixel art, either before
/// the console, which is what is left without a display. `lines` is stdin as the probe
/// left it, for the console to read on from.
#[cfg(play_ui)]
fn open_interface(lines: Option<std::sync::mpsc::Receiver<String>>) {
    init_cpu_dispatch();
    #[cfg(windowed)]
    if display_available() {
        drop(lines);
        #[cfg(feature = "gui-studio")]
        if let Err(e) = studio::run() {
            eprintln!("studio: {e}");
        }
        #[cfg(all(feature = "gui", not(feature = "gui-studio")))]
        gui::run(None);
        return;
    }
    #[cfg(feature = "console")]
    console::run(gaiachess::play::engine::MAX_LEVEL, false, lines);
    #[cfg(not(feature = "console"))]
    drop(lines);
}

/// What the interface probe already took off stdin, if it ran at all.
#[derive(Default)]
struct ProbedStdin {
    /// `None` when no probe ran: the UCI loop then opens stdin itself, as it always has.
    rx: Option<std::sync::mpsc::Receiver<String>>,
    /// A line read during the probe, to be handled before any that follow it.
    first: Option<String>,
}

/// Runs `f` on a thread with a 32 MB stack, for the depth of the search recursion —
/// PGO inlining pushes frames well past what the default stack holds.
#[cfg(not(target_arch = "wasm32"))]
fn on_deep_stack(f: impl FnOnce() + Send + 'static) {
    let builder = std::thread::Builder::new().stack_size(32 * 1024 * 1024);
    let handler = builder.spawn(f).expect("failed to spawn main thread");
    handler.join().unwrap();
}

/// WebAssembly has no threads to move the work onto, so the stack has to be asked for at
/// link time instead: `-C link-arg=-zstack-size=…`. This build exists to run `bench`
/// under a wasm runtime, which is how the vector backends are checked against each other.
#[cfg(target_arch = "wasm32")]
fn on_deep_stack(f: impl FnOnce() + Send + 'static) {
    f();
}

fn main() {
    // An embedded build hands its lines to whoever hosts it; run as a program on a computer
    // (bench, matches), it prints them, as every other build does.
    #[cfg(feature = "embedded")]
    gaiachess::out::set_sink(Some(Box::new(|line: &str| println!("{line}"))));

    // Before any thread exists, and before anything could pin one: the processors the
    // engine may use are the ones it was started on.
    gaiachess::numa::capture_startup_affinity();

    // Before the command line is even parsed: a GUI-subsystem program starts out with no
    // console, and `--help` and `--version` are printed by the parser itself.
    #[cfg(all(windows, windowed))]
    win_console::attach_parent_console();

    let cmd = cmd().run();

    // The graphical interface must own the real main thread: platform event loops
    // refuse to run anywhere else. It is dispatched before the deep-stack worker
    // below is spawned, and gives the engine a thread of its own instead.
    #[cfg(feature = "gui")]
    if let Cmd::Gui {
        shot,
        shot_scene,
        shot_moves,
        shot_clicks,
        shot_hover,
        shot_drag,
        shot_drop,
        shot_fly,
        shot_flip,
        shot_selfplay,
        level,
        shot_ticks,
        shot_scheme,
        shot_clock,
        shot_lang,
    } = &cmd
    {
        init_cpu_dispatch();
        gui::run(shot.as_deref().map(|path| gui::Shot {
            path,
            scene: shot_scene,
            moves: shot_moves,
            clicks: shot_clicks,
            hover: shot_hover,
            drag: shot_drag,
            drop: shot_drop,
            fly: shot_fly,
            flip: *shot_flip,
            selfplay: *shot_selfplay,
            level: *level,
            ticks: *shot_ticks,
            scheme: *shot_scheme,
            clock: *shot_clock,
            lang: shot_lang,
        }));
        return;
    }

    #[cfg(feature = "console")]
    if let Cmd::Play { level, black } = &cmd {
        init_cpu_dispatch();
        console::run(*level, *black, None);
        return;
    }

    #[cfg(feature = "gui-studio")]
    if let Cmd::Studio {
        shot,
        shot_board,
        shot_icon,
        shot_fen,
        shot_moves,
        shot_select,
        shot_2d,
        shot_sheet,
        shot_hint,
        shot_resign,
        shot_black,
        shot_level,
        shot_lang,
        shot_dark,
        shot_width,
        shot_height,
        shot_samples,
        shot_studio,
        shot_yaw,
        shot_render,
        shot_frames,
        shot_clicks,
        shot_drag,
        shot_hold,
        shot_moves_panel,
        shot_control,
        shot_about,
        shot_midflight,
        shot_free,
        shot_edit,
        shot_analysis,
        shot_analysis_depth,
        shot_review,
        shot_view,
        shot_brightness,
        shot_ambient,
    } = &cmd
    {
        init_cpu_dispatch();
        let result = if let Some(path) = shot_icon {
            gaiachess::studio::shot::icon(path, *shot_height as i32, *shot_samples)
        } else if let Some(path) = shot_board {
            gaiachess::studio::shot::board3d(
                path,
                shot_fen,
                *shot_height as i32,
                *shot_samples,
                shot_studio,
                *shot_yaw,
                shot_render,
            )
        } else if let Some(path) = shot {
            gaiachess::studio::shot::app(&gaiachess::studio::shot::AppShot {
                path,
                width: *shot_width,
                height: *shot_height,
                fen: shot_fen,
                moves: shot_moves,
                select: shot_select,
                flat: *shot_2d,
                sheet: *shot_sheet,
                hint: *shot_hint,
                resign: *shot_resign,
                black: *shot_black,
                level: *shot_level,
                lang: shot_lang,
                dark: *shot_dark,
                studio: shot_studio,
                samples: *shot_samples,
                frames: *shot_frames,
                clicks: shot_clicks,
                drag: shot_drag,
                hold: *shot_hold,
                moves_panel: *shot_moves_panel,
                control: *shot_control,
                about: *shot_about,
                midflight: *shot_midflight,
                free: *shot_free,
                edit: *shot_edit,
                analysis: *shot_analysis,
                analysis_depth: *shot_analysis_depth,
                review: *shot_review,
                view: *shot_view,
                brightness: *shot_brightness,
                ambient: *shot_ambient,
            })
        } else {
            gaiachess::studio::run()
        };
        if let Err(e) = result {
            eprintln!("studio: {e}");
            std::process::exit(1);
        }
        return;
    }

    #[allow(unused_mut)]
    let mut stdin = ProbedStdin::default();

    // A bare launch is ambiguous: either something is about to drive the engine over
    // stdin, or a player has started the game. Listen briefly and let the silence
    // decide.
    #[cfg(play_ui)]
    if let Cmd::Uci(mode) = &cmd
        && !mode.no_gui
        && can_play_here()
    {
        // No input channel of any kind — started from the desktop, with neither a console
        // nor a launcher behind us. Nothing will ever speak the protocol on this one, so
        // listening for it would do nothing but keep a player waiting.
        #[cfg(all(windows, windowed))]
        if !win_console::stdin_is_readable() {
            open_interface(None);
            return;
        }

        // A TTY is the only ambiguous stdin: a player at a terminal, or someone
        // typing UCI by hand. A live pipe is a GUI or a match manager — wait
        // forever, as the protocol requires (Fritz 17 can take more than 2 s to
        // speak). An already-closed stdin is a desktop launcher: open the board.
        use std::io::IsTerminal;
        let tty = std::io::stdin().is_terminal();
        let rx = uci::spawn_stdin_reader();
        let window = if tty {
            PROBE_WINDOW
        } else {
            // Long enough for the reader to notice EOF; short enough that a live
            // pipe with nothing on it yet is not mistaken for silence.
            Duration::from_millis(20)
        };
        match rx.recv_timeout(window) {
            Ok(line) => {
                stdin.rx = Some(rx);
                stdin.first = Some(line);
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) if !tty => {
                // Live pipe, no data yet: UCI, wait indefinitely.
                stdin.rx = Some(rx);
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout)
            | Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                open_interface(Some(rx));
                return;
            }
        }
    }

    on_deep_stack(move || real_main(cmd, stdin));
}

fn real_main(cmd: Cmd, stdin: ProbedStdin) {
    init_cpu_dispatch();

    match cmd {
        Cmd::Uci(_) => uci::uci_loop(
            stdin.rx.unwrap_or_else(uci::spawn_stdin_reader),
            stdin.first,
        ),
        Cmd::Perft { depth, fen } => {
            let fen = fen.unwrap_or_else(|| {
                String::from("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
            });
            let mut pos = match position::Position::from_fen(&fen) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("Invalid FEN: {e}");
                    std::process::exit(1);
                }
            };
            perft::divide(&mut pos, depth);
        }
        Cmd::Bench {
            depth,
            stats,
            runs,
            verbose,
            threads,
        } => {
            if stats {
                bench::run_stats(depth, runs, verbose);
            } else {
                bench::run(depth, threads);
            }
        }
        #[cfg(feature = "datagen")]
        Cmd::Relabel {
            input,
            output,
            nodes,
            threads,
            max_positions,
        } => {
            relabel::run(&input, &output, nodes, threads, max_positions);
        }
        #[cfg(feature = "datagen")]
        Cmd::Datagen {
            threads,
            positions,
            depth,
            nodes,
            dfrc,
            seed,
            yes,
            output,
            book,
            syzygy,
        } => {
            #[cfg(feature = "syzygy")]
            if let Some(ref path) = syzygy
                && !tb::init(path)
            {
                eprintln!("WARNING: Failed to load Syzygy tablebases from {path}");
            }
            #[cfg(not(feature = "syzygy"))]
            if syzygy.is_some() {
                eprintln!("WARNING: --syzygy requires --features syzygy (ignored)");
            }
            datagen::run(
                threads,
                positions,
                depth,
                nodes,
                dfrc,
                seed,
                yes,
                &output,
                book.as_deref(),
            );
        }
        #[cfg(any(feature = "stats", feature = "tree"))]
        Cmd::Dump {
            depth,
            nodes,
            tt_mb,
            stats,
            tree,
            min_record_depth,
            qs_moves,
            max_mb,
            moves,
            syzygy,
            gaiatb,
            no_gaiatb,
            nalimov,
            nalimov_cache,
            chess960,
            fen,
        } => {
            // The dump searches the tree a game would: the tables the UCI loop loads by
            // default are loaded here by default too.
            #[cfg(feature = "syzygy")]
            if let Some(ref path) = syzygy
                && !tb::init(path)
            {
                eprintln!("WARNING: Failed to load Syzygy tablebases from {path}");
            }
            #[cfg(not(feature = "syzygy"))]
            if syzygy.is_some() {
                eprintln!("WARNING: --syzygy requires --features syzygy (ignored)");
            }
            if gaiatb && no_gaiatb {
                eprintln!("WARNING: --gaiatb and --no-gaiatb both given: GaiaTB stays unloaded");
            }
            #[cfg(all(feature = "gaiatb", gaiatb_embedded))]
            if !no_gaiatb && !dtm::init() {
                eprintln!("WARNING: failed to load the embedded GaiaTB tables");
            }
            #[cfg(not(all(feature = "gaiatb", gaiatb_embedded)))]
            if gaiatb {
                eprintln!(
                    "WARNING: --gaiatb requires --features gaiatb with embedded tables (ignored)"
                );
            }
            #[cfg(feature = "nalimov")]
            {
                // The cache first: the prober is built with the size configured at init.
                if let Some(mb) = nalimov_cache {
                    nalimov::set_cache_size_mb(mb.clamp(1, 1024));
                }
                if let Some(ref paths) = nalimov {
                    if nalimov::init(paths) {
                        eprintln!(
                            "Nalimov tablebases loaded ({}-piece) from {paths}",
                            nalimov::max_pieces()
                        );
                    } else {
                        eprintln!("WARNING: Failed to load Nalimov tablebases from {paths}");
                    }
                }
            }
            #[cfg(not(feature = "nalimov"))]
            if nalimov.is_some() || nalimov_cache.is_some() {
                eprintln!("WARNING: --nalimov requires --features nalimov (ignored)");
            }
            let opts = dump::DumpOptions {
                fen,
                moves: moves.split_whitespace().map(String::from).collect(),
                depth,
                nodes,
                tt_mb,
                stats_out: stats,
                tree_out: tree,
                min_record_depth,
                qs_moves,
                max_mb,
                chess960,
            };
            dump::run(&opts);
        }
        Cmd::Threats { fen } => {
            let pos = position::Position::from_fen(&fen).expect("invalid FEN");
            nnue::threats::dump_features(&pos);
        }
        Cmd::Ftperm {
            input,
            output,
            epd,
            positions,
            passes,
            threads,
        } => {
            let threads = if threads == 0 {
                std::thread::available_parallelism().map_or(1, |n| n.get())
            } else {
                threads
            };
            if let Err(e) = nnue::ftperm::run(&input, &output, &epd, positions, passes, threads) {
                eprintln!("ftperm: {e}");
                std::process::exit(1);
            }
        }
        Cmd::Evalbench { epd, rounds } => bench::run_eval(&epd, rounds),
        Cmd::Info => {
            println!("GaiaChess {}", env!("CARGO_PKG_VERSION"));
            println!();
            println!(
                "Build:       {}",
                if cfg!(debug_assertions) {
                    "debug"
                } else {
                    "release"
                }
            );
            println!(
                "Compiler:    {}",
                option_env!("RUSTC_VERSION").unwrap_or("unknown")
            );
            println!(
                "Commit:      {}",
                option_env!("GIT_HASH").unwrap_or("unknown")
            );
            println!(
                "Date:        {}",
                option_env!("BUILD_DATE").unwrap_or("unknown")
            );
            let eval = if cfg!(feature = "nnue") {
                "NNUE"
            } else {
                "PeSTO"
            };
            println!("Eval:        {eval}");
            if cfg!(feature = "nnue") {
                println!("Network:     {}", option_env!("MODEL").unwrap_or("unknown"));
                println!(
                    "Arch hash:   {:#010x}",
                    gaiachess::net::integrity::ARCH_HASH
                );
                println!("Shared net:  {}", gaiachess::shm::describe());
            }
            #[cfg(feature = "gaiatb")]
            println!("Shared TB:   {}", gaiachess::dtm::describe_sharing());
            // On x86-64 the SIMD paths are resolved from CPUID at startup; the
            // report shows what this machine actually runs, not what the build
            // could. Other architectures have a single compile-time backend.
            #[cfg(target_arch = "x86_64")]
            {
                use gaiachess::cpu;
                let d = cpu::get_or_init();
                let forced = match d.forced {
                    Some(cap) => format!(" (GAIA_SIMD={} forced)", cap.name()),
                    None => String::new(),
                };
                let how = if cpu::statically_pinned() {
                    "static"
                } else {
                    "runtime"
                };
                let threats_forced = if d.threats_forced {
                    " (GAIA_THREATS forced)"
                } else {
                    ""
                };
                println!(
                    "SIMD:        {} ({how}), nnz {}, move threats {}{threats_forced}, quiet moves {}{forced}",
                    d.tier.name(),
                    d.nnz.name(),
                    d.threats.name(),
                    cpu::effective_movelist().name(),
                );
                let slider = cpu::effective_attacks();
                let setwise = if cpu::effective_setwise512() {
                    "AVX-512 Kogge-Stone"
                } else {
                    "per-piece loop"
                };
                let pext_note = if d.pext_forced {
                    " (GAIA_PEXT forced)"
                } else {
                    ""
                };
                let how = if cfg!(gaia_dist) { "runtime" } else { "static" };
                println!(
                    "Movegen:     {} ({how}), setwise {setwise}{pext_note}",
                    slider.name()
                );
            }
            #[cfg(target_arch = "aarch64")]
            {
                let simd = gaiachess::net::simd_label();
                let how = if cfg!(target_feature = "dotprod") {
                    "static"
                } else {
                    "runtime"
                };
                println!("SIMD:        {simd} ({how})");
                println!("Movegen:     Hyperbola Quintessence (rbit), setwise per-piece loop");
            }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            {
                let simd = if cfg!(all(target_arch = "wasm32", target_feature = "simd128")) {
                    "wasm simd128"
                } else {
                    "scalar"
                };
                println!("SIMD:        {simd}");
                println!("Movegen:     magic, setwise per-piece loop");
            }
            let mut features = Vec::new();
            if cfg!(feature = "nnue") {
                features.push("NNUE");
            }
            if cfg!(feature = "syzygy") {
                features.push("Syzygy");
            }
            if cfg!(feature = "gaiatb") {
                features.push("GaiaTB");
            }
            if cfg!(feature = "online-tb") {
                features.push("OnlineTB");
            }
            if cfg!(feature = "spsa") {
                features.push("SPSA");
            }
            if cfg!(feature = "gui") {
                features.push("GUI");
            }
            if cfg!(feature = "gui-studio") {
                features.push("Studio");
            }
            if cfg!(feature = "console") {
                features.push("Console");
            }
            if features.is_empty() {
                features.push("none");
            }
            println!("Features:    {}", features.join(", "));
            println!(
                "OS:          {}/{}",
                std::env::consts::OS,
                std::env::consts::ARCH
            );
        }
        #[cfg(feature = "gui")]
        Cmd::Gui { .. } => unreachable!("the gui command is dispatched from main()"),
        #[cfg(feature = "gui-studio")]
        Cmd::Studio { .. } => unreachable!("the studio command is dispatched from main()"),
        #[cfg(feature = "console")]
        Cmd::Play { .. } => unreachable!("the play command is dispatched from main()"),
        Cmd::Spsa { json } => {
            #[cfg(feature = "spsa")]
            {
                if json {
                    println!("{}", tune::emit_json());
                } else {
                    println!("{}", tune::emit_csv());
                }
            }
            #[cfg(not(feature = "spsa"))]
            {
                let _ = json;
                eprintln!("SPSA tuning not enabled. Rebuild with: cargo build --features spsa");
                std::process::exit(1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::assert_matches;

    /// The bare invocation is caught by a hidden variant that must consume nothing, or
    /// `gaiachess` on its own stops working. Adding the `--no-gui` switch to it is
    /// exactly the kind of change that could break that, so it is pinned here.
    #[test]
    fn a_bare_launch_still_lands_on_the_uci_catch_all() {
        let none: &[&str] = &[];
        let parsed = cmd().run_inner(none).expect("a bare launch must parse");
        assert_matches!(parsed, Cmd::Uci(UciMode { no_gui: false }));

        let flag: &[&str] = &["--no-gui"];
        let parsed = cmd().run_inner(flag).expect("--no-gui must parse");
        assert_matches!(parsed, Cmd::Uci(UciMode { no_gui: true }));
    }
}
