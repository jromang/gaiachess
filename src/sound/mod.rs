//! The interfaces' sounds: made at start-up from a few numbers each (`synth`), played
//! through the sound card or the host (`audio`). Shared by the pixel-art interface and
//! the studio.

pub mod audio;
pub mod synth;
#[cfg(feature = "gui-studio")]
pub mod wood;
