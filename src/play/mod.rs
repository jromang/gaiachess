//! Playing a game against the engine, whatever draws it.
//!
//! The rules of a game in progress, the clocks and the engine kept off the drawing
//! thread are the same for every front-end -- the pixel-art window, the egui studio and
//! the console -- so they live here, apart from any of them.

pub mod clock;
pub mod engine;
pub mod game;
pub mod review;
#[cfg(not(target_arch = "wasm32"))]
pub mod analysis;
pub mod san;
pub mod tempo;
#[cfg(not(target_arch = "wasm32"))]
pub mod uci_engine;
#[cfg(not(target_arch = "wasm32"))]
pub mod session;
