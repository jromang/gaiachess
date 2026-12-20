//! The 64-bit atomics the engine uses.
//!
//! Every target Gaia has shipped on has them, and there they are std's own types: naming them
//! through this module compiles to exactly the same code. A target without them (the ESP32-P4,
//! RV32 with 32-bit atomics only) gets `portable-atomic`'s, which take a lock.

#[cfg(target_has_atomic = "64")]
pub use std::sync::atomic::{AtomicI64, AtomicU64};

#[cfg(not(target_has_atomic = "64"))]
pub use portable_atomic::{AtomicI64, AtomicU64};
