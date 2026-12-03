//! The 3D board: a path tracer ported from the C++ one of the author's tournament
//! manager, with the camera, picking and ghost of a dragged piece around it.

pub mod bvh;
pub mod camera;
#[cfg(feature = "studio-optix")]
pub mod optix;
pub mod pieces;
pub mod renderer;
pub mod view;
pub mod studios;
