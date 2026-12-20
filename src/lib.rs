//! GaiaChess — a UCI chess engine targeting AMD Zen 4 (AVX2/AVX-512).
//!
//! Everything the engine is lives here, so that more than one front end can be built on
//! top of it: the command-line binary, and a WebAssembly build whose interface and search
//! run as two separate modules and cannot therefore share a single `main`.

// Declared first, and with `macro_use`: `out!` and `outerr!` have to be in scope for
// every module below.
#[macro_use]
pub mod out;
pub mod mostat;
pub mod ttstat;
pub mod qsstat;

pub mod atomic64;
pub mod bitboard;
pub mod book;
#[cfg(target_arch = "x86_64")]
pub mod cpu;
mod cpuload;
pub mod cuckoo;
pub mod doubt;
pub mod eval;
pub mod history;
pub mod largemem;
pub mod lmr_factorized;
pub mod movegen;
pub mod movepick;
pub mod nnue;
#[cfg(feature = "nnue-p4")]
pub mod nnue_p4;
pub mod numa;
pub mod perft;
pub mod position;
pub mod progress;
pub mod search;
pub mod see;
pub mod simd_attacks;
pub mod skill;
pub mod stats;
pub mod time;
pub mod timeman;
pub mod tt;
pub mod tune;
pub mod types;
pub mod wdl;
pub mod zobrist;
// The module is always compiled, because it is where the recording macros live and
// they have to expand to nothing in an ordinary build. Its wire protocol is then
// unused, which is the point: the table is a contract with the Python parser and stays
// complete whether or not this build records anything.
pub mod bench;
pub mod bench_stats;
#[cfg(all(feature = "console", not(target_arch = "wasm32")))]
pub mod console;
#[cfg(feature = "datagen")]
pub mod datagen;
#[cfg(feature = "gaiatb")]
pub mod dtm;
#[cfg(any(feature = "stats", feature = "tree"))]
pub mod dump;
#[cfg(feature = "gui-core")]
pub mod gui;
#[cfg(feature = "nalimov")]
pub mod nalimov;
#[cfg(any(not(target_arch = "wasm32"), feature = "gui-core"))]
pub mod play;
#[cfg(feature = "online-tb")]
pub mod online_tb;
#[cfg(feature = "datagen")]
pub mod relabel;
pub mod shm;
#[cfg(any(feature = "gui-core", feature = "gui-studio"))]
pub mod sound;
#[cfg(all(feature = "gui-studio", not(any(target_os = "haiku", target_arch = "wasm32"))))]
pub mod studio;
pub mod tb;
pub mod threads;
pub mod workers;
#[cfg_attr(not(feature = "tree"), allow(dead_code))]
pub mod tree;
pub mod uci;
#[cfg(all(windows, windowed))]
pub mod win_console;

/// The network the search evaluates with: GaiaNet-T9 (`nnue`), or P4-B (`nnue_p4`) with the
/// feature `nnue-p4`.
#[cfg(not(feature = "nnue-p4"))]
pub use nnue as net;
#[cfg(feature = "nnue-p4")]
pub use nnue_p4 as net;

/// Selects the runtime SIMD and slider implementations. Must run before any search.
///
/// On x86-64 this resolves the runtime dispatch (NNUE kernel tier, attack kind,
/// weight permutation) from CPUID once and builds whatever tables the elected
/// paths need. On aarch64 it elects NEON vs NEON+DOTPROD from HWCAP. Other
/// architectures have a single compile-time backend.
pub fn init_cpu_dispatch() {
    #[cfg(target_arch = "x86_64")]
    cpu::init();
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    nnue::kernels::arm::init();

    // Table data for the AVX2 per-piece attack path, the compile-time floor of
    // AVX2-baseline builds (the runtime election only ever moves PEXT on top).
    #[cfg(target_feature = "avx2")]
    simd_attacks::init();
}
