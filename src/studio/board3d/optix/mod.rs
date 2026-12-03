//! The 3D board traced and denoised with OptiX (feature `studio-optix`, #474): the C++ of
//! `host.cpp` behind `gaia_optix.h`, the device programs of `trace.cu` (the path tracer
//! of `shaders/trace.frag`, ported) embedded as OptiX-IR and `kernels.cu` as PTX.
//!
//! The tracer fills the same accumulation images as the OpenGL one, so the renderer's
//! chain after it (filter, display, overlay, ghost) is the same for both; the denoiser
//! writes where the a-trous filter does. CUDA and OptiX are loaded from the NVIDIA driver
//! when a tracer is made: on any other machine [`Tracer::new`] says why not, and the
//! renderer draws with OpenGL.

use std::ffi::{c_char, c_int, c_uint};
use std::ptr::NonNull;

use super::pieces::PieceMesh;

const TRACE_IR: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/optix_trace.optixir"));
const KERNELS_PTX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/optix_kernels.ptx"));

pub const MAX_LIGHTS: usize = 4;
pub const MAX_PIECES: usize = 40;
pub const MESHES: usize = 6;

/// The images, in the order of the OpenGL textures given to [`Tracer::resize`].
pub const RADIANCE: usize = 0;
pub const GUIDE: usize = 1;
pub const GEOMETRY: usize = 2;
pub const DENOISED: usize = 3;
pub const IMAGES: usize = 4;

/// What changes from one image to the next (`GaiaFrame`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Frame {
    pub cam_pos: [f32; 3],
    pub cam_right: [f32; 3],
    pub cam_up: [f32; 3],
    pub cam_forward: [f32; 3],
    pub tan_half_fov: f32,
    pub aperture: f32,
    pub focus_dist: f32,
    pub bounces: c_int,
    pub seed: c_int,
    pub light_count: c_int,
    pub light_c: [[f32; 3]; MAX_LIGHTS],
    pub light_u: [[f32; 3]; MAX_LIGHTS],
    pub light_v: [[f32; 3]; MAX_LIGHTS],
    pub light_l: [[f32; 3]; MAX_LIGHTS],
    pub light_cdf: [f32; MAX_LIGHTS],
    pub light_sun: [f32; MAX_LIGHTS],
    pub sky: [f32; 3],
    pub backdrop: [f32; 3],
    pub floor: [f32; 4],
    pub floor_surface: [f32; 3],
    pub varnish: [f32; 2],
}

/// A piece on the board (`GaiaPiece`): its base, its turn round y, its mesh.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Piece {
    pub x: f32,
    pub z: f32,
    pub cos: f32,
    pub sin: f32,
    pub kind: c_int,
    pub black: c_int,
}

#[repr(C)]
struct Mesh {
    positions: *const f32,
    normals: *const f32,
    indices: *const c_uint,
    vertex_count: c_uint,
    triangle_count: c_uint,
}

// The layouts host.cpp asserts on its side.
const _: () = assert!(std::mem::size_of::<Frame>() == 356);
const _: () = assert!(std::mem::size_of::<Piece>() == 24);
const _: () = assert!(std::mem::size_of::<Mesh>() == 32);

#[repr(C)]
struct Raw {
    _opaque: [u8; 0],
}

unsafe extern "C" {
    fn gaia_optix_create(
        trace: *const c_char,
        trace_len: usize,
        kernels_ptx: *const c_char,
        kernels_len: usize,
        gl_interop: c_int,
        error: *mut c_char,
        error_len: usize,
    ) -> *mut Raw;
    fn gaia_optix_destroy(o: *mut Raw);
    fn gaia_optix_error(o: *const Raw) -> *const c_char;
    fn gaia_optix_info(
        o: *mut Raw,
        name: *mut c_char,
        name_len: usize,
        interop: *mut c_int,
        free_bytes: *mut usize,
        total_bytes: *mut usize,
    ) -> c_int;
    fn gaia_optix_set_meshes(o: *mut Raw, meshes: *const Mesh, count: c_int) -> c_int;
    fn gaia_optix_set_pieces(o: *mut Raw, pieces: *const Piece, count: c_int) -> c_int;
    fn gaia_optix_resize(
        o: *mut Raw,
        width: c_int,
        height: c_int,
        textures: *const c_uint,
        denoiser: c_int,
    ) -> c_int;
    fn gaia_optix_has_denoiser(o: *const Raw) -> c_int;
    fn gaia_optix_clear(o: *mut Raw) -> c_int;
    fn gaia_optix_trace(o: *mut Raw, frame: *const Frame, first_sample: c_int, samples: c_int) -> c_int;
    fn gaia_optix_sample_ms(o: *mut Raw) -> f32;
    fn gaia_optix_publish(o: *mut Raw) -> c_int;
    fn gaia_optix_fetch(o: *mut Raw) -> c_int;
    fn gaia_optix_download(o: *mut Raw, image: c_int, out: *mut f32) -> c_int;
    fn gaia_optix_upload(o: *mut Raw, image: c_int, data: *const f32) -> c_int;
    fn gaia_optix_denoise(o: *mut Raw) -> c_int;
}

/// The text of a C string the library owns or filled.
fn text(p: *const c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    // SAFETY: the library hands out zero-terminated strings that outlive this call.
    unsafe { std::ffi::CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

pub struct Tracer {
    raw: NonNull<Raw>,
    /// The NVIDIA device it runs on.
    pub device: String,
    /// The images go straight to OpenGL's textures (both on that device), rather than
    /// through host memory.
    pub interop: bool,
    width: i32,
    height: i32,
}

impl Tracer {
    /// With `gl_interop`, the OpenGL context must be current: the tracer then runs on its
    /// device if that is an NVIDIA one, and shares its textures. Why not, when it cannot.
    pub fn new(gl_interop: bool, meshes: &[PieceMesh]) -> Result<Tracer, String> {
        debug_assert!(meshes.len() <= MESHES, "{} meshes", meshes.len());
        let mut error = [0 as c_char; 1024];
        // SAFETY: the programs are byte slices of their stated lengths; the error buffer is
        // writable for its length.
        let raw = unsafe {
            gaia_optix_create(
                TRACE_IR.as_ptr().cast(),
                TRACE_IR.len(),
                KERNELS_PTX.as_ptr().cast(),
                KERNELS_PTX.len(),
                c_int::from(gl_interop),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        let Some(raw) = NonNull::new(raw) else {
            return Err(text(error.as_ptr()));
        };
        let mut tracer = Tracer {
            raw,
            device: String::new(),
            interop: false,
            width: 0,
            height: 0,
        };
        let mut name = [0 as c_char; 256];
        let mut interop = 0;
        // SAFETY: the tracer is alive; the buffers are writable for their lengths.
        tracer.check(unsafe {
            gaia_optix_info(
                raw.as_ptr(),
                name.as_mut_ptr(),
                name.len(),
                &mut interop,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        })?;
        tracer.device = text(name.as_ptr());
        tracer.interop = interop != 0;

        let gpu_meshes: Vec<Mesh> = meshes
            .iter()
            .map(|m| {
                debug_assert_eq!(m.positions.len(), m.normals.len());
                debug_assert_eq!(m.positions.len() % 3, 0);
                debug_assert_eq!(m.indices.len() % 3, 0);
                debug_assert!(m.indices.iter().all(|&i| (i as usize) < m.positions.len() / 3));
                Mesh {
                    positions: m.positions.as_ptr(),
                    normals: m.normals.as_ptr(),
                    indices: m.indices.as_ptr(),
                    vertex_count: (m.positions.len() / 3) as c_uint,
                    triangle_count: (m.indices.len() / 3) as c_uint,
                }
            })
            .collect();
        // SAFETY: each mesh points into a Vec that outlives the call, its counts are its
        // lengths; the library copies them to the device before returning.
        tracer.check(unsafe {
            gaia_optix_set_meshes(raw.as_ptr(), gpu_meshes.as_ptr(), gpu_meshes.len() as c_int)
        })?;
        Ok(tracer)
    }

    fn check(&self, code: c_int) -> Result<(), String> {
        if code == 0 {
            Ok(())
        } else {
            // SAFETY: the tracer is alive; its error string lives until its next call.
            Err(text(unsafe { gaia_optix_error(self.raw.as_ptr()) }))
        }
    }

    /// The device's free and total memory, in bytes.
    pub fn memory(&mut self) -> Result<(usize, usize), String> {
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: the tracer is alive; the outputs are writable.
        self.check(unsafe {
            gaia_optix_info(
                self.raw.as_ptr(),
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                &mut free,
                &mut total,
            )
        })?;
        Ok((free, total))
    }

    pub fn set_pieces(&mut self, pieces: &[Piece]) -> Result<(), String> {
        debug_assert!(pieces.len() <= MAX_PIECES, "{} pieces", pieces.len());
        debug_assert!(pieces.iter().all(|p| (0..MESHES as c_int).contains(&p.kind)));
        let count = pieces.len().min(MAX_PIECES);
        // SAFETY: `count` pieces are readable at the pointer.
        self.check(unsafe { gaia_optix_set_pieces(self.raw.as_ptr(), pieces.as_ptr(), count as c_int) })
    }

    /// The images' size and OpenGL textures (radiance, guide, geometry: RGBA32F; the
    /// filter's: RGBA16F), the denoiser set up for that size or not. Clears the
    /// accumulation.
    pub fn resize(&mut self, width: i32, height: i32, textures: [u32; IMAGES], denoiser: bool) -> Result<(), String> {
        debug_assert!(width > 0 && height > 0, "{width}x{height}");
        // SAFETY: the tracer is alive; four texture names are readable at the pointer.
        self.check(unsafe {
            gaia_optix_resize(self.raw.as_ptr(), width, height, textures.as_ptr(), c_int::from(denoiser))
        })?;
        self.width = width;
        self.height = height;
        Ok(())
    }

    /// Whether the last [`Tracer::resize`] that asked for the denoiser got it; if not,
    /// why (too little memory left on the card).
    pub fn denoiser(&self) -> Result<(), String> {
        // SAFETY: the tracer is alive.
        if unsafe { gaia_optix_has_denoiser(self.raw.as_ptr()) } != 0 {
            Ok(())
        } else {
            // SAFETY: as above; the message lives until the next call.
            Err(text(unsafe { gaia_optix_error(self.raw.as_ptr()) }))
        }
    }

    pub fn clear(&mut self) -> Result<(), String> {
        // SAFETY: the tracer is alive.
        self.check(unsafe { gaia_optix_clear(self.raw.as_ptr()) })
    }

    /// `samples` more samples of each pixel, numbered from `first`. Asynchronous.
    pub fn trace(&mut self, frame: &Frame, first: i32, samples: i32) -> Result<(), String> {
        debug_assert!(first >= 0 && samples > 0, "{first} {samples}");
        debug_assert!((0..=MAX_LIGHTS as c_int).contains(&frame.light_count));
        // SAFETY: the tracer is alive; the frame is read before the call returns.
        self.check(unsafe { gaia_optix_trace(self.raw.as_ptr(), frame, first, samples) })
    }

    /// GPU time of one sample over the image, from the last timed launch that finished.
    pub fn sample_ms(&mut self) -> Option<f64> {
        // SAFETY: the tracer is alive.
        let ms = unsafe { gaia_optix_sample_ms(self.raw.as_ptr()) };
        (ms > 0.0).then_some(f64::from(ms))
    }

    /// The accumulation into the shared OpenGL textures (interop only).
    pub fn publish(&mut self) -> Result<(), String> {
        debug_assert!(self.interop);
        // SAFETY: the tracer is alive, the OpenGL context current.
        self.check(unsafe { gaia_optix_publish(self.raw.as_ptr()) })
    }

    /// The shared OpenGL textures into the accumulation (interop only).
    pub fn fetch(&mut self) -> Result<(), String> {
        debug_assert!(self.interop);
        // SAFETY: the tracer is alive, the OpenGL context current.
        self.check(unsafe { gaia_optix_fetch(self.raw.as_ptr()) })
    }

    fn pixels(&self) -> usize {
        self.width.max(0) as usize * self.height.max(0) as usize
    }

    /// An image into host memory, 4 floats a pixel, rows bottom up.
    pub fn download(&mut self, image: usize, out: &mut Vec<f32>) -> Result<(), String> {
        debug_assert!(image < IMAGES);
        out.resize(self.pixels() * 4, 0.0);
        // SAFETY: `out` holds the image's 4 floats a pixel.
        self.check(unsafe { gaia_optix_download(self.raw.as_ptr(), image as c_int, out.as_mut_ptr()) })
    }

    /// An accumulation image from host memory, 4 floats a pixel, rows bottom up.
    pub fn upload(&mut self, image: usize, data: &[f32]) -> Result<(), String> {
        debug_assert!(image < DENOISED);
        if data.len() < self.pixels() * 4 {
            return Err(format!("{} floats for a {}x{} image", data.len(), self.width, self.height));
        }
        // SAFETY: `data` holds the image's 4 floats a pixel.
        self.check(unsafe { gaia_optix_upload(self.raw.as_ptr(), image as c_int, data.as_ptr()) })
    }

    /// The AI denoiser on the accumulation, its result (the light, divided by the albedo)
    /// into the filter's texture, or ready for a download of [`DENOISED`].
    pub fn denoise(&mut self) -> Result<(), String> {
        // SAFETY: the tracer is alive, the OpenGL context current.
        self.check(unsafe { gaia_optix_denoise(self.raw.as_ptr()) })
    }
}

impl Drop for Tracer {
    fn drop(&mut self) {
        // SAFETY: made by gaia_optix_create, destroyed once.
        unsafe { gaia_optix_destroy(self.raw.as_ptr()) };
    }
}
