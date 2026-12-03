//! The 3D board: a path tracer in a fragment shader (OpenGL 3.3), progressive.
//!
//! Every frame adds samples to an accumulation buffer within a time budget, the image
//! converging while the scene stays still; once it has the samples asked for, nothing
//! more is drawn and the GPU rests. Any change (a move, the camera, the light) starts it
//! over.
//!
//! While samples are few, an edge-aware wavelet filter (a-trous, guided by the first
//! hit's normal, distance and albedo, and by the variance of each pixel) shows a clean
//! image; it fades out as the samples make it needless.
//!
//! The scene is small and mostly analytic: the board is a box, the studio round it a
//! seamless sweep, the lights rectangles, and only the pieces are meshes, six of them
//! instanced on the squares (`bvh.rs`).
//!
//! With the feature `studio-optix`, OptiX can take either step on an NVIDIA card
//! ([`Backend`]): its tracer fills the same accumulation, its AI denoiser writes where the
//! wavelet filter does. Whatever it cannot do, OpenGL does.

#![allow(unsafe_op_in_unsafe_fn)]

use std::sync::Arc;

use eframe::glow::{self, HasContext};

use super::bvh;
use super::camera::{
    Camera, PieceShape, PlacedPiece, Vec3, profile_of, square_centre, view_of,
    view_projection,
};
use super::pieces::{self, Kind, PieceMesh};
use super::studios::{MAX_LIGHTS, STUDIOS, blackbody, jitter, linear};

/// Straight (not premultiplied) RGBA, 0 to 255.
pub type Rgba = [u8; 4];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lighting {
    /// One of [`STUDIOS`].
    pub studio: usize,
    /// The studio's own, unless changed.
    pub exposure: f32,
    /// Its lights' power.
    pub lights: f32,
    /// Its ceiling's glow.
    pub ambient: f32,
    pub bounces: i32,
}

impl Default for Lighting {
    fn default() -> Lighting {
        Lighting {
            studio: 0,
            exposure: 1.3,
            lights: 1.0,
            ambient: 1.0,
            bounces: 3,
        }
    }
}

/// The board's finish: its clear varnish, how much of it (0: waxed, matt) and how rough
/// (0.02: a mirror, 0.4: satin).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Finish {
    pub varnish: f32,
    pub varnish_rough: f32,
}

impl Default for Finish {
    fn default() -> Finish {
        Finish {
            varnish: 1.0,
            varnish_rough: 0.07,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mark {
    #[default]
    None,
    Dot,
    Ring,
    Check,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Arrow {
    /// Squares, 0 = a1 ... 63 = h8.
    pub from: usize,
    pub to: usize,
    pub colour: Rgba,
    /// A shaft in dashes.
    pub dashed: bool,
}

/// What is laid over the board, as the 2D board draws it: tints over squares, a dot or a
/// ring on a square, a disc under a king in check, arrows. Drawn when the image is shown,
/// over the surface of the board; where a piece hides it, the arrows, dots and rings show
/// faintly through.
#[derive(Clone, Debug, PartialEq)]
pub struct Overlay {
    /// The colours laid over each square, composed into one.
    pub tint: [Rgba; 64],
    pub mark: [Mark; 64],
    /// Of the dots and rings.
    pub mark_colour: Rgba,
    pub check_colour: Rgba,
    /// Drawn in order, the first [`Overlay::MAX_ARROWS`].
    pub arrows: Vec<Arrow>,
}

impl Default for Overlay {
    fn default() -> Overlay {
        Overlay {
            tint: [[0; 4]; 64],
            mark: [Mark::None; 64],
            mark_colour: [0; 4],
            check_colour: [0; 4],
            arrows: Vec::new(),
        }
    }
}

impl Overlay {
    pub const MAX_ARROWS: usize = 8;

    /// `colour` laid over what the square has already.
    pub fn add_tint(&mut self, square: usize, colour: Rgba) {
        if square > 63 {
            return;
        }
        let channel = |c: Rgba, i: usize| f32::from(c[i]) / 255.0;
        let under = self.tint[square];
        let (a2, a1) = (channel(colour, 3), channel(under, 3));
        let a = a2 + a1 * (1.0 - a2);
        if a <= 0.0 {
            return;
        }
        let mut out = [0u8; 4];
        out[3] = (a * 255.0).round() as u8;
        for i in 0..3 {
            let c = (channel(colour, i) * a2 + channel(under, i) * a1 * (1.0 - a2)) / a;
            out[i] = (c.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        self.tint[square] = out;
    }
}

/// A piece dragged with the pointer: drawn by rasterization over the traced image,
/// translucent, `camera::GHOST_LIFT` above the board where the pointer is, and hidden wherever
/// the image shows something nearer the camera (its first hits' distance), so that it
/// passes behind the pieces in front of it. The image is not traced again while it moves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ghost {
    pub kind: Kind,
    pub black: bool,
    /// Where its base stands, in squares (`camera::ghost_at`).
    pub x: f32,
    pub z: f32,
    /// The square it was taken from, for its turn as it stands there.
    pub square: usize,
    /// How high its base floats above the board, in squares.
    pub lift: f32,
    /// 1: solid, as a piece being played; less, as one held by the pointer.
    pub opacity: f32,
}

/// Who does which step: OpenGL's tracer or OptiX's, the wavelet filter or OptiX's AI
/// denoiser. OptiX only with the feature `studio-optix`, on an NVIDIA card; OpenGL
/// otherwise, whatever is asked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Backend {
    pub optix_trace: bool,
    pub optix_denoise: bool,
}

impl Backend {
    /// The four choices, in the order the interface lists them.
    pub const ALL: [Backend; 4] = [
        Backend {
            optix_trace: false,
            optix_denoise: false,
        },
        Backend {
            optix_trace: false,
            optix_denoise: true,
        },
        Backend {
            optix_trace: true,
            optix_denoise: false,
        },
        Backend {
            optix_trace: true,
            optix_denoise: true,
        },
    ];

    pub fn optix(self) -> bool {
        self.optix_trace || self.optix_denoise
    }

    /// `gl`, `optix-denoise`, `optix-trace`, `optix` (both).
    pub fn parse(name: &str) -> Option<Backend> {
        let i = ["gl", "optix-denoise", "optix-trace", "optix"]
            .iter()
            .position(|n| *n == name)?;
        Some(Backend::ALL[i])
    }
}

const TRACE: &str = include_str!("shaders/trace.frag");
const PREPARE: &str = include_str!("shaders/prepare.frag");
const ATROUS: &str = include_str!("shaders/atrous.frag");
const DISPLAY: &str = include_str!("shaders/display.frag");

/// A triangle covering the viewport, from `gl_VertexID` alone.
const FULLSCREEN_VERTEX: &str = r"#version 330 core
void main() {
    vec2 p = vec2(float((gl_VertexID & 1) << 2) - 1.0, float((gl_VertexID & 2) << 1) - 1.0);
    gl_Position = vec4(p, 0.0, 1.0);
}
";

/// The ghost: the piece's mesh turned and placed as `trace.frag` places a piece, seen
/// through the same camera.
const GHOST_VERTEX: &str = r"#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
uniform mat4 uViewProj;
uniform vec4 uPlace;  // its base, and its turn round y
out vec3 vWorld, vNormal;
void main() {
    float c = cos(uPlace.w), s = sin(uPlace.w);
    vNormal     = vec3(c * aNormal.x - s * aNormal.z, aNormal.y, s * aNormal.x + c * aNormal.z);
    vWorld      = vec3(c * aPos.x - s * aPos.z, aPos.y, s * aPos.x + c * aPos.z) + uPlace.xyz;
    gl_Position = uViewProj * vec4(vWorld, 1.0);
}
";

/// Lit by the studio's main light, outlined against the board, translucent; hidden where
/// the traced image shows something nearer: the mean distance of its first hits, with a
/// soft edge where a pixel's samples saw two depths.
const GHOST_FRAGMENT: &str = r"#version 330 core
in vec3 vWorld, vNormal;
out vec4 outColor;
uniform sampler2D uRadiance, uGeometry;
uniform vec2 uScale;  // traced size over shown size
uniform vec3 uCamPos, uLight;
uniform int uBlack;
uniform float uOpacity;
void main() {
    ivec2 p     = clamp(ivec2(gl_FragCoord.xy * uScale), ivec2(0), textureSize(uGeometry, 0) - 1);
    float n     = min(max(texelFetch(uRadiance, p, 0).a, 1.0), 64.0);
    float scene = texelFetch(uGeometry, p, 0).w / n;
    float d     = distance(vWorld, uCamPos);
    float seen  = scene > 0.0 ? 1.0 - smoothstep(scene - 0.02, scene + 0.05, d) : 1.0;
    vec3 v      = normalize(uCamPos - vWorld);
    vec3 nn     = normalize(vNormal);
    if (dot(nn, v) < 0.0) nn = -nn;
    float lit  = max(dot(nn, uLight), 0.0);
    float rim  = pow(1.0 - max(dot(nn, v), 0.0), 3.0);
    // Held by the pointer, translucent: an outlined shape. Being played, solid: as close to
    // the traced pieces as a rasterized one gets, lacquered, its highlight from the light.
    bool solid  = uOpacity > 0.99;
    vec3 base   = uBlack == 1 ? (solid ? vec3(0.055, 0.045, 0.04) : vec3(0.17, 0.14, 0.13))
                              : (solid ? vec3(0.80, 0.74, 0.64) : vec3(0.95, 0.90, 0.80));
    float shine = pow(max(dot(nn, normalize(uLight + v)), 0.0), 60.0);
    vec3 c      = solid ? base * (0.35 + 0.75 * lit) + vec3(0.55) * shine + vec3(0.08) * rim
                        : base * (0.45 + 0.6 * lit) + vec3(0.35) * rim;
    outColor   = vec4(min(c, vec3(1.0)), uOpacity * seen);
}
";

// The render targets: the accumulation (radiance, guide, geometry), the denoiser's, the
// image shown.
const RADIANCE: usize = 0;
const GUIDE: usize = 1;
const GEOMETRY: usize = 2;
const FILTER_A: usize = 3;
const FILTER_B: usize = 4;
const GEOMETRY_MEAN: usize = 5;
const DISPLAY_TARGET: usize = 6;
const TARGETS: usize = 7;

/// The 32 pieces of a game, and a few to spare.
const MAX_INSTANCES: usize = 40;

type Program = glow::Program;

/// The GL objects that exist once the targets have a size.
struct Targets {
    textures: [glow::Texture; TARGETS],
    accum: glow::Framebuffer,
    prepare: glow::Framebuffer,
    filter: [glow::Framebuffer; 2],
    display: glow::Framebuffer,
    ghost_depth: glow::Renderbuffer,
}

pub struct Renderer {
    gl: Arc<glow::Context>,
    meshes: Vec<PieceMesh>,
    shapes: Vec<PieceShape>,
    roots: Vec<i32>,
    overlay: Overlay,
    ghosts: Vec<Ghost>,
    pieces: Vec<PlacedPiece>,
    camera: Camera,
    lighting: Lighting,
    finish: Finish,

    trace: Program,
    prepare: Program,
    atrous: Program,
    display: Program,
    ghost_program: Program,
    vao: glow::VertexArray,
    ghost_vaos: Vec<glow::VertexArray>,
    ghost_buffers: Vec<glow::Buffer>,
    /// Nodes, triangles, normals.
    buffers: [glow::Buffer; 3],
    buffer_textures: [glow::Texture; 3],
    queries: [glow::Query; 2],
    query_pending: [bool; 2],
    query_steps: [i32; 2],
    query_bands: [i32; 2],
    query_next: usize,
    targets: Option<Targets>,
    /// 16 floats per piece.
    instances: Vec<f32>,
    instances_dirty: bool,
    /// Where the last filter pass wrote.
    filter_result: usize,
    /// The traced image.
    width: i32,
    height: i32,
    /// The image shown.
    out_width: i32,
    out_height: i32,
    scale: i32,
    samples: i32,
    target_samples: i32,
    bands: i32,
    band: i32,
    /// The samples the filter last ran on.
    filtered: i32,
    pass_ms: f64,
    dirty: bool,
    denoise: bool,
    seed: i32,
    /// The OptiX tracer and denoiser, when asked for.
    #[cfg(feature = "studio-optix")]
    optix: OptixGlue,
}

/// What the renderer keeps of OptiX: what was asked, the tracer once made, why not if it
/// could not be.
#[cfg(feature = "studio-optix")]
#[derive(Default)]
struct OptixGlue {
    wanted: Backend,
    tracer: Option<super::optix::Tracer>,
    /// Why OptiX is not used: it is not tried again.
    failed: Option<String>,
    /// The size of the tracer's images, and whether its denoiser was asked for at that
    /// size; why the card had no room for it, if it had not.
    size: (i32, i32),
    denoiser: bool,
    denoiser_off: Option<String>,
    /// The largest image the tracer was sized for, in pixels.
    largest: i32,
    pieces_dirty: bool,
    /// Host memory for the images, when OpenGL runs on another device; when they last
    /// crossed over, and whether the guides changed since.
    host: Vec<f32>,
    published: Option<std::time::Instant>,
    guides_stale: bool,
    /// GAIA_OPTIX_BUDGET_MS: the most a frame gives the tracer, to share the card with
    /// other work (a network training, say); the image takes longer to converge.
    budget_cap: Option<f64>,
}

/// What the trace shader's uniforms carry, worked out once for either tracer.
struct Scene {
    eye: Vec3,
    right: Vec3,
    up: Vec3,
    forward: Vec3,
    tan_half_fov: f32,
    aperture: f32,
    focus_dist: f32,
    bounces: i32,
    lights: Vec<RectLight>,
    /// The lights picked by their power.
    cdf: Vec<f32>,
    /// 0 for a rectangle; for a sun, the cosine of its angular radius.
    sun: [f32; MAX_LIGHTS],
    sky: Vec3,
    backdrop: Vec3,
    floor: [f32; 4],
    floor_surface: [f32; 3],
    varnish: [f32; 2],
}

unsafe fn compile(gl: &glow::Context, kind: u32, source: &str) -> Result<glow::Shader, String> {
    let shader = gl.create_shader(kind)?;
    gl.shader_source(shader, source);
    gl.compile_shader(shader);
    if gl.get_shader_compile_status(shader) {
        Ok(shader)
    } else {
        let log = gl.get_shader_info_log(shader);
        gl.delete_shader(shader);
        Err(log)
    }
}

unsafe fn link(gl: &glow::Context, vertex: &str, fragment: &str) -> Result<Program, String> {
    let vs = compile(gl, glow::VERTEX_SHADER, vertex)?;
    let fs = match compile(gl, glow::FRAGMENT_SHADER, fragment) {
        Ok(fs) => fs,
        Err(e) => {
            gl.delete_shader(vs);
            return Err(e);
        }
    };
    let program = gl.create_program()?;
    gl.attach_shader(program, vs);
    gl.attach_shader(program, fs);
    gl.link_program(program);
    gl.delete_shader(vs);
    gl.delete_shader(fs);
    if gl.get_program_link_status(program) {
        Ok(program)
    } else {
        let log = gl.get_program_info_log(program);
        gl.delete_program(program);
        Err(log)
    }
}

/// A rectangular light at `centre`, w by h squares, facing `target`.
struct RectLight {
    centre: Vec3,
    u: Vec3,
    v: Vec3,
    radiance: Vec3,
    area: f32,
}

fn rect_light(centre: Vec3, target: Vec3, w: f32, h: f32, radiance: Vec3) -> RectLight {
    let n = (target - centre).normalize();
    // Its width level; along x for one that faces straight down or up.
    let u = if n.y.abs() > 0.999 {
        Vec3::new(1.0, 0.0, 0.0)
    } else {
        n.cross(Vec3::new(0.0, 1.0, 0.0)).normalize()
    };
    // u x v = n: the side that shines.
    let v = n.cross(u);
    RectLight {
        centre,
        u: u * w,
        v: v * h,
        radiance,
        area: w * h,
    }
}

fn rgba_f(c: Rgba) -> [f32; 4] {
    c.map(|x| f32::from(x) / 255.0)
}

impl Renderer {
    /// With a current OpenGL 3.3 context. The reason otherwise.
    pub fn new(gl: Arc<glow::Context>) -> Result<Renderer, String> {
        let meshes = pieces::decode(pieces::PACK).ok_or("the pieces' data is damaged")?;
        let shapes = meshes
            .iter()
            .map(|m| PieceShape {
                radius: m.radius,
                height: m.height,
                profile: profile_of(&m.positions, &m.indices, m.height),
            })
            .collect();
        let bvh = bvh::build(&meshes);
        unsafe {
            let programs = [TRACE, PREPARE, ATROUS, DISPLAY]
                .iter()
                .map(|f| link(&gl, FULLSCREEN_VERTEX, f))
                .collect::<Result<Vec<_>, _>>()?;
            let ghost_program = link(&gl, GHOST_VERTEX, GHOST_FRAGMENT)?;

            let mut buffers = Vec::new();
            let mut buffer_textures = Vec::new();
            for data in [&bvh.nodes, &bvh.triangles, &bvh.normals] {
                let buffer = gl.create_buffer()?;
                gl.bind_buffer(glow::TEXTURE_BUFFER, Some(buffer));
                gl.buffer_data_u8_slice(
                    glow::TEXTURE_BUFFER,
                    bytemuck_f32(data),
                    glow::STATIC_DRAW,
                );
                let texture = gl.create_texture()?;
                gl.bind_texture(glow::TEXTURE_BUFFER, Some(texture));
                gl.tex_buffer(glow::TEXTURE_BUFFER, glow::RGBA32F, Some(buffer));
                buffers.push(buffer);
                buffer_textures.push(texture);
            }
            gl.bind_texture(glow::TEXTURE_BUFFER, None);
            gl.bind_buffer(glow::TEXTURE_BUFFER, None);
            let vao = gl.create_vertex_array()?;
            let queries = [gl.create_query()?, gl.create_query()?];

            // The ghost's meshes, drawn as they are.
            let mut ghost_vaos = Vec::new();
            let mut ghost_buffers = Vec::new();
            for m in &meshes {
                let vao = gl.create_vertex_array()?;
                gl.bind_vertex_array(Some(vao));
                for (a, attribute) in [&m.positions, &m.normals].into_iter().enumerate() {
                    let buffer = gl.create_buffer()?;
                    gl.bind_buffer(glow::ARRAY_BUFFER, Some(buffer));
                    gl.buffer_data_u8_slice(
                        glow::ARRAY_BUFFER,
                        bytemuck_f32(attribute),
                        glow::STATIC_DRAW,
                    );
                    gl.vertex_attrib_pointer_f32(a as u32, 3, glow::FLOAT, false, 0, 0);
                    gl.enable_vertex_attrib_array(a as u32);
                    ghost_buffers.push(buffer);
                }
                let buffer = gl.create_buffer()?;
                gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(buffer));
                let bytes: Vec<u8> = m.indices.iter().flat_map(|i| i.to_ne_bytes()).collect();
                gl.buffer_data_u8_slice(glow::ELEMENT_ARRAY_BUFFER, &bytes, glow::STATIC_DRAW);
                ghost_buffers.push(buffer);
                ghost_vaos.push(vao);
            }
            gl.bind_vertex_array(None);
            gl.bind_buffer(glow::ARRAY_BUFFER, None);

            Ok(Renderer {
                gl,
                meshes,
                shapes,
                roots: bvh.roots,
                overlay: Overlay::default(),
                ghosts: Vec::new(),
                pieces: Vec::new(),
                camera: Camera::default(),
                lighting: Lighting::default(),
                finish: Finish::default(),
                trace: programs[0],
                prepare: programs[1],
                atrous: programs[2],
                display: programs[3],
                ghost_program,
                vao,
                ghost_vaos,
                ghost_buffers,
                buffers: [buffers[0], buffers[1], buffers[2]],
                buffer_textures: [buffer_textures[0], buffer_textures[1], buffer_textures[2]],
                queries,
                query_pending: [false; 2],
                query_steps: [0; 2],
                query_bands: [1; 2],
                query_next: 0,
                targets: None,
                instances: Vec::new(),
                instances_dirty: true,
                filter_result: FILTER_A,
                width: 0,
                height: 0,
                out_width: 0,
                out_height: 0,
                scale: 1,
                samples: 0,
                target_samples: 1024,
                bands: 1,
                band: 0,
                filtered: -1,
                pass_ms: 0.0,
                dirty: true,
                denoise: true,
                seed: 0,
                #[cfg(feature = "studio-optix")]
                optix: OptixGlue::default(),
            })
        }
    }

    fn restart(&mut self) {
        self.samples = 0;
        self.band = 0;
        self.dirty = true;
        self.filtered = -1;
    }

    pub fn set_pieces(&mut self, pieces: &[PlacedPiece]) {
        if pieces == self.pieces.as_slice() {
            return;
        }
        self.pieces = pieces.to_vec();
        self.instances_dirty = true;
        self.restart();
    }

    pub fn set_camera(&mut self, camera: Camera) {
        if camera == self.camera {
            return;
        }
        self.camera = camera;
        self.restart();
    }

    pub fn set_lighting(&mut self, lighting: Lighting) {
        if lighting == self.lighting {
            return;
        }
        // The exposure is applied when the image is shown: the samples stay good.
        let old = self.lighting;
        let exposure_only = lighting.studio == old.studio
            && lighting.lights == old.lights
            && lighting.ambient == old.ambient
            && lighting.bounces == old.bounces;
        self.lighting = lighting;
        if exposure_only {
            self.dirty = true;
        } else {
            self.restart();
        }
    }

    pub fn set_finish(&mut self, finish: Finish) {
        if finish == self.finish {
            return;
        }
        self.finish = finish;
        self.restart();
    }

    /// The samples to refine to. The picture goes on from where it is: more samples are
    /// added to it, or it stops where it stands if it already has enough.
    pub fn set_target_samples(&mut self, samples: i32) {
        self.target_samples = samples.max(1);
    }

    /// Shown at once: the samples stay good.
    pub fn set_overlay(&mut self, overlay: &Overlay) {
        if *overlay != self.overlay {
            self.overlay = overlay.clone();
            self.dirty = true;
        }
    }

    /// Shown at once: the samples stay good.
    pub fn set_ghosts(&mut self, ghosts: &[Ghost]) {
        if ghosts != self.ghosts.as_slice() {
            self.ghosts = ghosts.to_vec();
            self.dirty = true;
        }
    }

    /// Another series of random numbers: for measuring the noise against a reference.
    pub fn set_seed(&mut self, seed: i32) {
        if seed != self.seed {
            self.seed = seed;
            self.restart();
        }
    }

    pub fn set_denoise(&mut self, on: bool) {
        if on != self.denoise {
            self.denoise = on;
            self.dirty = true;
            self.filtered = -1;
        }
    }

    /// Who traces and who denoises. A change of tracer starts the image over; a change of
    /// filter only filters it again.
    pub fn set_backend(&mut self, backend: Backend) {
        #[cfg(feature = "studio-optix")]
        if backend != self.optix.wanted {
            let tracer_changed = backend.optix_trace != self.optix.wanted.optix_trace;
            self.optix.wanted = backend;
            // Another choice: OptiX is tried again if it failed.
            self.optix.failed = None;
            if tracer_changed {
                self.pass_ms = 0.0;
                self.restart();
            } else {
                self.dirty = true;
                self.filtered = -1;
            }
        }
        #[cfg(not(feature = "studio-optix"))]
        let _ = backend;
    }

    /// Who traces and who denoises now: what was asked, as far as OptiX could do it.
    pub fn backend(&self) -> Backend {
        #[cfg(feature = "studio-optix")]
        if self.optix.tracer.is_some() {
            return self.optix.wanted;
        }
        Backend::default()
    }

    /// The device OptiX runs on, or why it does not; `None` while it is not asked for.
    pub fn backend_note(&self) -> Option<String> {
        #[cfg(feature = "studio-optix")]
        {
            if let Some(e) = &self.optix.failed {
                return Some(format!("OptiX: {e}"));
            }
            if let Some(t) = &self.optix.tracer {
                let path = if t.interop { "shared with OpenGL" } else { "through host memory" };
                let mut note = format!("OptiX on {} ({path})", t.device);
                if let Some(e) = &self.optix.denoiser_off {
                    note += &format!("; denoiser off: {e}");
                }
                return Some(note);
            }
        }
        None
    }

    /// The image shown: RGBA8, rows bottom up. `None` before the first [`Renderer::render`].
    pub fn texture(&self) -> Option<glow::Texture> {
        self.targets.as_ref().map(|t| t.textures[DISPLAY_TARGET])
    }

    pub fn width(&self) -> i32 {
        self.out_width
    }

    pub fn scale(&self) -> i32 {
        self.scale
    }

    pub fn samples(&self) -> i32 {
        self.samples
    }

    /// GPU time of a sample over the whole image.
    pub fn pass_ms(&self) -> f64 {
        self.pass_ms
    }

    pub fn converged(&self) -> bool {
        self.samples >= self.target_samples
    }

    pub fn camera(&self) -> &Camera {
        &self.camera
    }

    pub fn pieces(&self) -> &[PlacedPiece] {
        &self.pieces
    }

    /// The pieces' bounding cylinders and profiles, in the order of [`Kind`].
    pub fn shapes(&self) -> &[PieceShape] {
        &self.shapes
    }

    /// Each piece as 4 vec4 uniforms of the trace shader: the same for every pixel, read
    /// from the uniforms' registers.
    fn upload_instances(&mut self) {
        self.instances.clear();
        for p in self.pieces.iter().take(MAX_INSTANCES) {
            let c = square_centre(p.square);
            // The knight looks towards -z, the opponent of a white piece; a black piece
            // turned round.
            let angle = if p.black { std::f32::consts::PI } else { 0.0 } + jitter(p.square);
            let m = &self.meshes[p.kind.index()];
            let r = m.radius;
            self.instances.extend([c.x, c.z, angle.cos(), angle.sin()]);
            self.instances.extend([
                p.kind.index() as f32,
                if p.black { 1.0 } else { 0.0 },
                1.0,
                self.roots[p.kind.index()] as f32,
            ]);
            self.instances.extend([c.x - r, 0.0, c.z - r, 0.0]);
            self.instances.extend([c.x + r, m.height, c.z + r, 0.0]);
        }
        self.instances_dirty = false;
        #[cfg(feature = "studio-optix")]
        {
            self.optix.pieces_dirty = true;
        }
    }

    unsafe fn resize(&mut self, width: i32, height: i32) -> Result<(), String> {
        let gl = Arc::clone(&self.gl);
        if self.targets.is_none() {
            let mut textures = Vec::with_capacity(TARGETS);
            for _ in 0..TARGETS {
                textures.push(gl.create_texture()?);
            }
            self.targets = Some(Targets {
                textures: textures.try_into().expect("TARGETS textures"),
                accum: gl.create_framebuffer()?,
                prepare: gl.create_framebuffer()?,
                filter: [gl.create_framebuffer()?, gl.create_framebuffer()?],
                display: gl.create_framebuffer()?,
                ghost_depth: gl.create_renderbuffer()?,
            });
        }
        let t = self.targets.as_ref().expect("made above");
        self.width = width;
        self.height = height;
        // The timings were of another size: measured again, from a band of a few rows.
        self.pass_ms = 0.0;
        self.bands = (height / 32).max(1);
        // Sums over many samples need 32-bit floats; the filter's working images do with
        // 16.
        let formats = [
            glow::RGBA32F,
            glow::RGBA32F,
            glow::RGBA32F,
            glow::RGBA16F,
            glow::RGBA16F,
            glow::RGBA16F,
        ];
        for (i, &format) in formats.iter().enumerate() {
            gl.bind_texture(glow::TEXTURE_2D, Some(t.textures[i]));
            gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                format as i32,
                width,
                height,
                0,
                glow::RGBA,
                glow::FLOAT,
                glow::PixelUnpackData::Slice(None),
            );
            for (param, value) in [
                (glow::TEXTURE_MIN_FILTER, glow::NEAREST),
                (glow::TEXTURE_MAG_FILTER, glow::NEAREST),
                (glow::TEXTURE_WRAP_S, glow::CLAMP_TO_EDGE),
                (glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE),
            ] {
                gl.tex_parameter_i32(glow::TEXTURE_2D, param, value as i32);
            }
        }
        gl.bind_texture(glow::TEXTURE_2D, None);

        let previous = gl.get_parameter_framebuffer(glow::FRAMEBUFFER_BINDING);
        let attach = |fbo: glow::Framebuffer, targets: &[usize]| {
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
            let mut buffers = Vec::new();
            for (n, &target) in targets.iter().enumerate() {
                let attachment = glow::COLOR_ATTACHMENT0 + n as u32;
                gl.framebuffer_texture_2d(
                    glow::FRAMEBUFFER,
                    attachment,
                    glow::TEXTURE_2D,
                    Some(t.textures[target]),
                    0,
                );
                buffers.push(attachment);
            }
            gl.draw_buffers(&buffers);
        };
        attach(t.accum, &[RADIANCE, GUIDE, GEOMETRY]);
        attach(t.prepare, &[FILTER_A, GEOMETRY_MEAN]);
        attach(t.filter[0], &[FILTER_A]);
        attach(t.filter[1], &[FILTER_B]);
        gl.bind_framebuffer(glow::FRAMEBUFFER, previous);
        self.restart();
        Ok(())
    }

    unsafe fn resize_display(&mut self, width: i32, height: i32) {
        let gl = &self.gl;
        let t = self.targets.as_ref().expect("resize() made the targets");
        self.out_width = width;
        self.out_height = height;
        gl.bind_texture(glow::TEXTURE_2D, Some(t.textures[DISPLAY_TARGET]));
        gl.tex_image_2d(
            glow::TEXTURE_2D,
            0,
            glow::RGBA8 as i32,
            width,
            height,
            0,
            glow::RGBA,
            glow::UNSIGNED_BYTE,
            glow::PixelUnpackData::Slice(None),
        );
        for (param, value) in [
            (glow::TEXTURE_MIN_FILTER, glow::LINEAR),
            (glow::TEXTURE_MAG_FILTER, glow::LINEAR),
            (glow::TEXTURE_WRAP_S, glow::CLAMP_TO_EDGE),
            (glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE),
        ] {
            gl.tex_parameter_i32(glow::TEXTURE_2D, param, value as i32);
        }
        gl.bind_texture(glow::TEXTURE_2D, None);
        let previous = gl.get_parameter_framebuffer(glow::FRAMEBUFFER_BINDING);
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(t.display));
        gl.framebuffer_texture_2d(
            glow::FRAMEBUFFER,
            glow::COLOR_ATTACHMENT0,
            glow::TEXTURE_2D,
            Some(t.textures[DISPLAY_TARGET]),
            0,
        );
        // The ghost's own depth, so that its near side hides its far side.
        gl.bind_renderbuffer(glow::RENDERBUFFER, Some(t.ghost_depth));
        gl.renderbuffer_storage(glow::RENDERBUFFER, glow::DEPTH_COMPONENT24, width, height);
        gl.bind_renderbuffer(glow::RENDERBUFFER, None);
        gl.framebuffer_renderbuffer(
            glow::FRAMEBUFFER,
            glow::DEPTH_ATTACHMENT,
            glow::RENDERBUFFER,
            Some(t.ghost_depth),
        );
        gl.bind_framebuffer(glow::FRAMEBUFFER, previous);
        self.dirty = true;
    }

    unsafe fn trace_pass(&self, y0: i32, y1: i32) {
        let gl = &self.gl;
        let p = self.trace;
        let loc = |name: &str| gl.get_uniform_location(p, name);
        gl.use_program(Some(p));
        for (i, &texture) in self.buffer_textures.iter().enumerate() {
            gl.active_texture(glow::TEXTURE0 + i as u32);
            gl.bind_texture(glow::TEXTURE_BUFFER, Some(texture));
        }
        gl.uniform_1_i32(loc("uNodes").as_ref(), 0);
        gl.uniform_1_i32(loc("uTris").as_ref(), 1);
        gl.uniform_1_i32(loc("uNorms").as_ref(), 2);
        let count = self.instances.len() / 16;
        gl.uniform_1_i32(loc("uInstCount").as_ref(), count as i32);
        if count > 0 {
            // Stored as count blocks of 4 vec4, sent as the 4 arrays, one vec4 of each
            // per piece.
            for (k, name) in ["uInstXf", "uInstInfo", "uInstMin", "uInstMax"]
                .iter()
                .enumerate()
            {
                let column: Vec<f32> = (0..count)
                    .flat_map(|i| self.instances[i * 16 + k * 4..][..4].iter().copied())
                    .collect();
                gl.uniform_4_f32_slice(loc(name).as_ref(), &column);
            }
        }
        // The squares' pieces, for walking the board square by square; the tallest
        // piece's top.
        let mut squares = [-1i32; 64];
        for (i, piece) in self.pieces.iter().take(count).enumerate() {
            squares[piece.square] = i as i32;
        }
        gl.uniform_1_i32_slice(loc("uSquare").as_ref(), &squares);
        let top = self.shapes.iter().map(|s| s.height).fold(0.0, f32::max);
        gl.uniform_1_f32(loc("uPieceTop").as_ref(), top + 1e-3);
        gl.uniform_2_f32(
            loc("uResolution").as_ref(),
            self.width as f32,
            self.height as f32,
        );
        gl.uniform_1_i32(loc("uSample").as_ref(), self.samples);
        gl.uniform_1_i32(loc("uSeed").as_ref(), self.seed);
        let s = self.scene();
        gl.uniform_1_i32(loc("uBounces").as_ref(), s.bounces);

        let v3 = |name: &str, v: Vec3| gl.uniform_3_f32(loc(name).as_ref(), v.x, v.y, v.z);
        v3("uCamPos", s.eye);
        v3("uCamRight", s.right);
        v3("uCamUp", s.up);
        v3("uCamForward", s.forward);
        gl.uniform_1_f32(loc("uTanHalfFov").as_ref(), s.tan_half_fov);
        gl.uniform_1_f32(loc("uAperture").as_ref(), s.aperture);
        gl.uniform_1_f32(loc("uFocusDist").as_ref(), s.focus_dist);

        let light_count = s.lights.len();
        gl.uniform_1_i32(loc("uLightCount").as_ref(), light_count as i32);
        if light_count > 0 {
            let flat = |f: &dyn Fn(&RectLight) -> Vec3| -> Vec<f32> {
                s.lights
                    .iter()
                    .flat_map(|r| {
                        let v = f(r);
                        [v.x, v.y, v.z]
                    })
                    .collect()
            };
            gl.uniform_3_f32_slice(loc("uLightC").as_ref(), &flat(&|r| r.centre));
            gl.uniform_3_f32_slice(loc("uLightU").as_ref(), &flat(&|r| r.u));
            gl.uniform_3_f32_slice(loc("uLightV").as_ref(), &flat(&|r| r.v));
            gl.uniform_3_f32_slice(loc("uLightL").as_ref(), &flat(&|r| r.radiance));
            gl.uniform_1_f32_slice(loc("uLightCdf").as_ref(), &s.cdf);
            gl.uniform_1_f32_slice(loc("uLightSun").as_ref(), &s.sun[..light_count]);
        }
        v3("uSky", s.sky);
        v3("uBackdrop", s.backdrop);
        let [r, g, b, weave] = s.floor;
        gl.uniform_4_f32(loc("uFloor").as_ref(), r, g, b, weave);
        let [rough, coat, coat_rough] = s.floor_surface;
        gl.uniform_3_f32(loc("uFloorSurface").as_ref(), rough, coat, coat_rough);
        gl.uniform_2_f32(loc("uVarnish").as_ref(), s.varnish[0], s.varnish[1]);

        gl.scissor(0, y0, self.width, y1 - y0);
        gl.draw_arrays(glow::TRIANGLES, 0, 3);
    }

    /// The camera, the lights, the studio and the finish, as the tracers take them.
    fn scene(&self) -> Scene {
        // A preview carries one bounce: less to compute, and far less noise for one
        // sample.
        let bounces = if self.scale > 1 {
            self.lighting.bounces.min(1)
        } else {
            self.lighting.bounces
        };

        // The camera: on a sphere round the target, a thin lens focused on it.
        let c = &self.camera;
        let view = view_of(c, self.width as f32 / self.height as f32);

        // The studio's lights, a light picked by its power; its ceiling's glow; its floor.
        let l = &self.lighting;
        let s = &STUDIOS[l.studio.min(STUDIOS.len() - 1)];
        let light_count = s.lights.len().min(MAX_LIGHTS);
        let mut lights = Vec::with_capacity(light_count);
        let mut power = [0.0f32; MAX_LIGHTS];
        let mut sun = [0.0f32; MAX_LIGHTS];
        let mut total = 0.0;
        for (i, sl) in s.lights.iter().take(light_count).enumerate() {
            let centre = Vec3::new(sl.centre[0], sl.centre[1], sl.centre[2]);
            let target = Vec3::new(sl.target[0], sl.target[1], sl.target[2]);
            let colour = blackbody(sl.kelvin) * (sl.radiance * l.lights);
            if sl.sun > 0.0 {
                // Its direction; the radiance of a disc of that size giving that light.
                let cos_max = (sl.sun * 0.5 * std::f32::consts::PI / 180.0).cos();
                lights.push(RectLight {
                    centre: (centre - target).normalize(),
                    u: Vec3::default(),
                    v: Vec3::default(),
                    radiance: colour * (1.0 / (std::f32::consts::TAU * (1.0 - cos_max))),
                    area: 0.0,
                });
                sun[i] = cos_max;
                // As a large light would bring to the board.
                power[i] = (colour.x + colour.y + colour.z) * 100.0;
            } else {
                let r = rect_light(centre, target, sl.width, sl.height, colour);
                power[i] = (r.radiance.x + r.radiance.y + r.radiance.z) * r.area + 1e-6;
                lights.push(r);
            }
            total += power[i];
        }
        let mut cdf = Vec::with_capacity(light_count);
        let mut acc = 0.0;
        for p in &power[..light_count] {
            acc += p / total;
            cdf.push(acc);
        }
        if let Some(last) = cdf.last_mut() {
            *last = 1.0;
        }
        debug_assert!(cdf.windows(2).all(|w| w[0] <= w[1]), "{cdf:?}");

        Scene {
            eye: view.eye,
            right: view.right,
            up: view.up,
            forward: view.forward,
            tan_half_fov: (c.fov_y / 2.0).tan(),
            aperture: c.aperture,
            focus_dist: c.distance,
            bounces,
            lights,
            cdf,
            sun,
            sky: blackbody(s.sky_kelvin) * (s.sky * l.ambient),
            backdrop: blackbody(s.sky_kelvin) * (s.backdrop * l.ambient),
            floor: [linear(s.floor[0]), linear(s.floor[1]), linear(s.floor[2]), s.weave],
            floor_surface: [s.rough, s.coat, s.coat_rough],
            varnish: [
                self.finish.varnish.clamp(0.0, 1.0),
                self.finish.varnish_rough.clamp(0.01, 1.0),
            ],
        }
    }

    /// The demodulated mean and its variance, then five a-trous steps of growing reach,
    /// edge-aware.
    unsafe fn filter_passes(&mut self) {
        let gl = &self.gl;
        let t = self.targets.as_ref().expect("targets exist while rendering");
        gl.disable(glow::BLEND);
        gl.disable(glow::SCISSOR_TEST);
        let bind = |unit: u32, target: usize| {
            gl.active_texture(glow::TEXTURE0 + unit);
            gl.bind_texture(glow::TEXTURE_2D, Some(t.textures[target]));
        };

        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(t.prepare));
        gl.use_program(Some(self.prepare));
        bind(0, RADIANCE);
        bind(1, GUIDE);
        bind(2, GEOMETRY);
        for (i, name) in ["uRadiance", "uGuide", "uGeometry"].iter().enumerate() {
            let l = gl.get_uniform_location(self.prepare, name);
            gl.uniform_1_i32(l.as_ref(), i as i32);
        }
        gl.draw_arrays(glow::TRIANGLES, 0, 3);

        gl.use_program(Some(self.atrous));
        let l = gl.get_uniform_location(self.atrous, "uIn");
        gl.uniform_1_i32(l.as_ref(), 0);
        let l = gl.get_uniform_location(self.atrous, "uGeometry");
        gl.uniform_1_i32(l.as_ref(), 1);
        let step_loc = gl.get_uniform_location(self.atrous, "uStep");
        bind(1, GEOMETRY_MEAN);
        let mut input = FILTER_A;
        for step in 0..5 {
            let out = if input == FILTER_A { FILTER_B } else { FILTER_A };
            let fbo = t.filter[if out == FILTER_A { 0 } else { 1 }];
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
            bind(0, input);
            gl.uniform_1_i32(step_loc.as_ref(), 1 << step);
            gl.draw_arrays(glow::TRIANGLES, 0, 3);
            input = out;
        }
        self.filter_result = input;
        self.filtered = self.samples;
    }

    unsafe fn display_pass(&self) {
        let gl = &self.gl;
        let t = self.targets.as_ref().expect("targets exist while rendering");
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(t.display));
        gl.disable(glow::BLEND);
        gl.disable(glow::SCISSOR_TEST);
        let p = self.display;
        let loc = |name: &str| gl.get_uniform_location(p, name);
        gl.use_program(Some(p));
        let inputs = [RADIANCE, GUIDE, self.filter_result, GEOMETRY];
        let names = ["uRadiance", "uGuide", "uFiltered", "uGeometry"];
        for (i, (&input, name)) in inputs.iter().zip(names).enumerate() {
            gl.active_texture(glow::TEXTURE0 + i as u32);
            gl.bind_texture(glow::TEXTURE_2D, Some(t.textures[input]));
            gl.uniform_1_i32(loc(name).as_ref(), i as i32);
        }
        let denoised = self.denoise && self.filtered >= 0;
        gl.uniform_1_i32(loc("uDenoise").as_ref(), i32::from(denoised));
        gl.uniform_1_f32(loc("uExposure").as_ref(), self.lighting.exposure);
        gl.uniform_2_f32(
            loc("uScale").as_ref(),
            self.width as f32 / self.out_width as f32,
            self.height as f32 / self.out_height as f32,
        );
        gl.uniform_2_f32(
            loc("uOutSize").as_ref(),
            self.out_width as f32,
            self.out_height as f32,
        );

        // The overlay: the camera's rays again, to find the board under each pixel.
        let view = view_of(&self.camera, self.out_width as f32 / self.out_height as f32);
        let v3 = |name: &str, v: Vec3| gl.uniform_3_f32(loc(name).as_ref(), v.x, v.y, v.z);
        v3("uCamPos", view.eye);
        v3("uCamRight", view.right);
        v3("uCamUp", view.up);
        v3("uCamForward", view.forward);
        gl.uniform_1_f32(loc("uTanHalfFov").as_ref(), view.tan_half_fov);
        let o = &self.overlay;
        let tint: Vec<f32> = o.tint.iter().flat_map(|&c| rgba_f(c)).collect();
        let marks: Vec<i32> = o.mark.iter().map(|&m| m as i32).collect();
        gl.uniform_4_f32_slice(loc("uTint").as_ref(), &tint);
        gl.uniform_1_i32_slice(loc("uMark").as_ref(), &marks);
        gl.uniform_4_f32_slice(loc("uMarkColour").as_ref(), &rgba_f(o.mark_colour));
        gl.uniform_4_f32_slice(loc("uCheckColour").as_ref(), &rgba_f(o.check_colour));
        let arrows = o.arrows.len().min(Overlay::MAX_ARROWS);
        let mut ends = Vec::with_capacity(arrows * 4);
        let mut colours = Vec::with_capacity(arrows * 4);
        let mut dashed = 0i32; // a bit per arrow
        for (i, a) in o.arrows.iter().take(arrows).enumerate() {
            let (from, to) = (square_centre(a.from), square_centre(a.to));
            ends.extend([from.x, from.z, to.x, to.z]);
            colours.extend(rgba_f(a.colour));
            if a.dashed {
                dashed |= 1 << i;
            }
        }
        gl.uniform_1_i32(loc("uArrowCount").as_ref(), arrows as i32);
        gl.uniform_1_i32(loc("uArrowDashed").as_ref(), dashed);
        if arrows > 0 {
            gl.uniform_4_f32_slice(loc("uArrow").as_ref(), &ends);
            gl.uniform_4_f32_slice(loc("uArrowColour").as_ref(), &colours);
        }

        gl.viewport(0, 0, self.out_width, self.out_height);
        gl.draw_arrays(glow::TRIANGLES, 0, 3);
    }

    /// Over the image the display pass made.
    unsafe fn ghost_pass(&self) {
        if self.ghosts.is_empty() {
            return;
        }
        let gl = &self.gl;
        let t = self.targets.as_ref().expect("targets exist while rendering");
        let p = self.ghost_program;
        let loc = |name: &str| gl.get_uniform_location(p, name);
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(t.display));
        gl.viewport(0, 0, self.out_width, self.out_height);
        gl.disable(glow::SCISSOR_TEST);
        gl.enable(glow::DEPTH_TEST);
        gl.depth_func(glow::LESS);
        gl.depth_mask(true);
        gl.clear(glow::DEPTH_BUFFER_BIT);
        // Over the image; its opacity left as it is, which the interface draws it with.
        gl.enable(glow::BLEND);
        gl.blend_equation(glow::FUNC_ADD);
        gl.blend_func_separate(glow::SRC_ALPHA, glow::ONE_MINUS_SRC_ALPHA, glow::ZERO, glow::ONE);
        gl.use_program(Some(p));

        let view = view_of(&self.camera, self.out_width as f32 / self.out_height as f32);
        let matrix = view_projection(&view, 0.05, 100.0);
        gl.uniform_matrix_4_f32_slice(loc("uViewProj").as_ref(), false, &matrix);
        gl.uniform_3_f32(loc("uCamPos").as_ref(), view.eye.x, view.eye.y, view.eye.z);
        // The studio's main light: the way to a sun, or to the centre of a soft box from
        // the board's.
        let s = &STUDIOS[self.lighting.studio.min(STUDIOS.len() - 1)];
        let key = &s.lights[0];
        let light = if key.sun > 0.0 {
            Vec3::new(
                key.centre[0] - key.target[0],
                key.centre[1] - key.target[1],
                key.centre[2] - key.target[2],
            )
        } else {
            Vec3::new(key.centre[0], key.centre[1], key.centre[2])
        }
        .normalize();
        gl.uniform_3_f32(loc("uLight").as_ref(), light.x, light.y, light.z);
        gl.uniform_2_f32(
            loc("uScale").as_ref(),
            self.width as f32 / self.out_width as f32,
            self.height as f32 / self.out_height as f32,
        );
        for (i, (input, name)) in [(RADIANCE, "uRadiance"), (GEOMETRY, "uGeometry")]
            .into_iter()
            .enumerate()
        {
            gl.active_texture(glow::TEXTURE0 + i as u32);
            gl.bind_texture(glow::TEXTURE_2D, Some(t.textures[input]));
            gl.uniform_1_i32(loc(name).as_ref(), i as i32);
        }
        for g in &self.ghosts {
            let turn = if g.black { std::f32::consts::PI } else { 0.0 } + jitter(g.square);
            gl.uniform_4_f32(loc("uPlace").as_ref(), g.x, g.lift, g.z, turn);
            gl.uniform_1_i32(loc("uBlack").as_ref(), i32::from(g.black));
            gl.uniform_1_f32(loc("uOpacity").as_ref(), g.opacity.clamp(0.0, 1.0));
            gl.bind_vertex_array(Some(self.ghost_vaos[g.kind.index()]));
            gl.draw_elements(
                glow::TRIANGLES,
                self.meshes[g.kind.index()].indices.len() as i32,
                glow::UNSIGNED_INT,
                0,
            );
        }
        gl.bind_vertex_array(Some(self.vao));
        gl.disable(glow::DEPTH_TEST);
        gl.disable(glow::BLEND);
    }

    /// A step of the image of that size within about `budget_ms` of GPU time. True if the
    /// image changed. With `scale` > 1 the image is traced at 1/scale of that size and
    /// shown stretched, a whole sample each frame: the preview while the camera moves.
    /// Back at scale 1, the preview stays shown until the image has a whole sample.
    pub fn render(&mut self, width: i32, height: i32, budget_ms: f64, scale: i32) -> bool {
        if width <= 0 || height <= 0 {
            return false;
        }
        unsafe { self.render_unsafe(width, height, budget_ms, scale) }
    }

    unsafe fn render_unsafe(&mut self, width: i32, height: i32, budget_ms: f64, scale: i32) -> bool {
        let scale = scale.clamp(1, 8);
        let (iw, ih) = ((width + scale - 1) / scale, (height + scale - 1) / scale);
        if iw != self.width || ih != self.height {
            if let Err(e) = self.resize(iw, ih) {
                debug_assert!(false, "render targets: {e}");
                return false;
            }
        }
        if width != self.out_width || height != self.out_height {
            self.resize_display(width, height);
        }
        self.scale = scale;
        if !self.dirty && self.converged() {
            return false;
        }

        let gl = Arc::clone(&self.gl);
        // Read the timings of the frames before, without waiting for them.
        for q in 0..2 {
            if !self.query_pending[q] {
                continue;
            }
            if gl.get_query_parameter_u32(self.queries[q], glow::QUERY_RESULT_AVAILABLE) == 0 {
                continue;
            }
            let ns = gl.get_query_parameter_u64(self.queries[q], glow::QUERY_RESULT);
            self.query_pending[q] = false;
            // A full pass over the image, from the bands that query timed.
            self.pass_ms = ns as f64 / 1e6 / f64::from(self.query_steps[q].max(1))
                * f64::from(self.query_bands[q]);
        }

        // What was bound before, given back at the end: the interface draws next.
        let previous_fbo = gl.get_parameter_framebuffer(glow::FRAMEBUFFER_BINDING);
        let previous_program = gl.get_parameter_program(glow::CURRENT_PROGRAM);
        let mut viewport = [0i32; 4];
        gl.get_parameter_i32_slice(glow::VIEWPORT, &mut viewport);
        let blend = gl.is_enabled(glow::BLEND);
        let scissor = gl.is_enabled(glow::SCISSOR_TEST);
        let depth = gl.is_enabled(glow::DEPTH_TEST);

        gl.bind_vertex_array(Some(self.vao));
        gl.viewport(0, 0, self.width, self.height);
        if self.instances_dirty {
            self.upload_instances();
        }
        let (optix_trace, optix_denoise) = self.optix_ready();

        if !self.converged() && !(optix_trace && self.optix_accumulated(budget_ms)) {
            self.gl_accumulate(budget_ms);
        }

        // The filter once per whole sample, while it is of use.
        if self.denoise
            && self.samples > 0
            && self.filtered != self.samples
            && self.samples < 4096
            && !(optix_denoise && self.optix_denoised())
        {
            self.filter_passes();
        }
        // What is shown stays until the new image has a whole sample.
        let show = self.samples > 0;
        if show {
            self.display_pass();
            if !self.ghosts.is_empty() {
                self.ghost_pass();
            }
        }
        self.dirty = !show;

        gl.bind_framebuffer(glow::FRAMEBUFFER, previous_fbo);
        gl.use_program(previous_program);
        gl.viewport(viewport[0], viewport[1], viewport[2], viewport[3]);
        for (on, cap) in [
            (blend, glow::BLEND),
            (scissor, glow::SCISSOR_TEST),
            (depth, glow::DEPTH_TEST),
        ] {
            if on {
                gl.enable(cap);
            } else {
                gl.disable(cap);
            }
        }
        gl.bind_vertex_array(None);
        gl.active_texture(glow::TEXTURE0);
        true
    }

    /// OpenGL's step: bands of rows of the next samples, within the budget.
    unsafe fn gl_accumulate(&mut self, budget_ms: f64) {
        let gl = Arc::clone(&self.gl);
        {
            let accum = self.targets.as_ref().expect("made by resize()").accum;
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(accum));
            if self.samples == 0 && self.band == 0 {
                gl.disable(glow::SCISSOR_TEST);
                gl.clear_color(0.0, 0.0, 0.0, 0.0);
                gl.clear(glow::COLOR_BUFFER_BIT);
            }
            gl.disable(glow::DEPTH_TEST);
            gl.enable(glow::BLEND);
            gl.blend_equation(glow::FUNC_ADD);
            gl.blend_func(glow::ONE, glow::ONE);
            gl.enable(glow::SCISSOR_TEST);

            // Bands of rows, as many as keep each within the budget; as many of them this
            // frame as fit in it.
            if self.band == 0 && self.pass_ms > 0.0 {
                self.bands = ((self.pass_ms / budget_ms).ceil() as i32).clamp(1, 64);
            }
            let per_band = if self.pass_ms > 0.0 {
                self.pass_ms / f64::from(self.bands)
            } else {
                budget_ms
            };
            // Until a pass is timed, one band; never more than a few samples in a frame,
            // whatever the timings say. A preview has its whole first sample at once.
            let mut steps = if self.pass_ms > 0.0 {
                ((budget_ms / per_band.max(0.05)) as i32).clamp(1, 4 * self.bands)
            } else {
                1
            };
            if self.scale > 1 && self.samples == 0 {
                steps = steps.max(self.bands - self.band);
            }
            let q = self.query_next;
            let timing = !self.query_pending[q];
            if timing {
                gl.begin_query(glow::TIME_ELAPSED, self.queries[q]);
            }
            let mut timed_steps = 0;
            while steps > 0 && !self.converged() {
                let y0 = self.height * self.band / self.bands;
                let y1 = self.height * (self.band + 1) / self.bands;
                self.trace_pass(y0, y1);
                timed_steps += 1;
                self.band += 1;
                if self.band == self.bands {
                    self.band = 0;
                    self.samples += 1;
                }
                steps -= 1;
            }
            if timing {
                gl.end_query(glow::TIME_ELAPSED);
                self.query_pending[q] = true;
                self.query_steps[q] = timed_steps;
                self.query_bands[q] = self.bands;
                self.query_next = 1 - q;
            }
        }
    }

    /// Whether OptiX traces and denoises this frame: the tracer made if it is asked for
    /// and was not, sized to the images, the pieces given to it.
    #[cfg(not(feature = "studio-optix"))]
    fn optix_ready(&mut self) -> (bool, bool) {
        (false, false)
    }

    #[cfg(not(feature = "studio-optix"))]
    fn optix_accumulated(&mut self, _budget_ms: f64) -> bool {
        false
    }

    #[cfg(not(feature = "studio-optix"))]
    fn optix_denoised(&mut self) -> bool {
        false
    }

    /// Whether OptiX added this frame's samples; if it failed, OpenGL takes over.
    #[cfg(feature = "studio-optix")]
    fn optix_accumulated(&mut self, budget_ms: f64) -> bool {
        // SAFETY: called from render(), the OpenGL context current.
        match unsafe { self.optix_accumulate(budget_ms) } {
            Ok(()) => true,
            Err(e) => {
                self.optix_fail(e);
                false
            }
        }
    }

    /// Whether OptiX's denoiser stands in for the wavelet filter. It runs when the samples
    /// have grown by a quarter since it last did (it costs more than the filter), and on
    /// the last; its picture stays shown in between.
    #[cfg(feature = "studio-optix")]
    fn optix_denoised(&mut self) -> bool {
        if self.optix.denoiser_off.is_some() {
            return false;
        }
        let grown =self.samples - self.filtered.max(0) >= (self.filtered / 4).max(1);
        if grown || self.converged() || self.filtered < 0 {
            // SAFETY: called from render(), the OpenGL context current.
            if let Err(e) = unsafe { self.optix_denoise() } {
                self.optix_fail(e);
            }
        }
        self.optix.tracer.is_some()
    }

    #[cfg(feature = "studio-optix")]
    fn optix_ready(&mut self) -> (bool, bool) {
        use super::optix::{Piece, Tracer};
        let wanted = self.optix.wanted;
        if !wanted.optix() || self.optix.failed.is_some() {
            if !wanted.optix() {
                // Not asked for any more: its memory given back.
                self.optix.tracer = None;
            }
            return (false, false);
        }
        if self.optix.tracer.is_none() {
            match Tracer::new(true, &self.meshes) {
                Ok(t) => {
                    eprintln!(
                        "studio: OptiX on {} ({})",
                        t.device,
                        if t.interop { "shared with OpenGL" } else { "through host memory" }
                    );
                    self.optix.tracer = Some(t);
                    self.optix.size = (0, 0);
                    self.optix.denoiser = false;
                    self.optix.denoiser_off = None;
                    self.optix.largest = 0;
                    self.optix.pieces_dirty = true;
                    self.optix.budget_cap = std::env::var("GAIA_OPTIX_BUDGET_MS")
                        .ok()
                        .and_then(|v| v.parse::<f64>().ok())
                        .filter(|ms| *ms > 0.0);
                }
                Err(e) => {
                    self.optix_fail(e);
                    return (false, false);
                }
            }
        }
        let size = (self.width, self.height);
        if self.optix.size != size || wanted.optix_denoise != self.optix.denoiser {
            let t = self.targets.as_ref().expect("made by resize()");
            let names = [RADIANCE, GUIDE, GEOMETRY, FILTER_A].map(|i| t.textures[i].0.get());
            let tracer = self.optix.tracer.as_mut().expect("made above");
            if let Err(e) = tracer.resize(size.0, size.1, names, wanted.optix_denoise) {
                self.optix_fail(e);
                return (false, false);
            }
            self.optix.size = size;
            self.optix.denoiser = wanted.optix_denoise;
            self.optix.denoiser_off = if wanted.optix_denoise { tracer.denoiser().err() } else { None };
            // Said when the memory grows, not at each turn of preview and image at rest.
            let pixels = size.0 * size.1;
            if pixels > self.optix.largest
                && let Ok((free, total)) = tracer.memory()
            {
                self.optix.largest = pixels;
                let denoiser = match (&self.optix.denoiser_off, wanted.optix_denoise) {
                    (_, false) => String::new(),
                    (None, true) => " with the denoiser".to_string(),
                    (Some(e), true) => format!(", denoiser off ({e})"),
                };
                eprintln!(
                    "studio: OptiX images {}x{}{denoiser}, {} MB of {} free",
                    size.0,
                    size.1,
                    free >> 20,
                    total >> 20
                );
            }
            // Its accumulation is cleared: the picture starts over if it traces it.
            if wanted.optix_trace {
                self.samples = 0;
                self.band = 0;
                self.filtered = -1;
            }
        }
        if self.optix.pieces_dirty {
            let pieces: Vec<Piece> = self
                .instances
                .chunks_exact(16)
                .map(|p| Piece {
                    x: p[0],
                    z: p[1],
                    cos: p[2],
                    sin: p[3],
                    kind: p[4] as i32,
                    black: i32::from(p[5] > 0.5),
                })
                .collect();
            let tracer = self.optix.tracer.as_mut().expect("made above");
            if let Err(e) = tracer.set_pieces(&pieces) {
                self.optix_fail(e);
                return (false, false);
            }
            self.optix.pieces_dirty = false;
        }
        (wanted.optix_trace, wanted.optix_denoise)
    }

    /// OptiX gave up: said once, and OpenGL draws from now on.
    #[cfg(feature = "studio-optix")]
    fn optix_fail(&mut self, error: String) {
        eprintln!("studio: OptiX unavailable, drawing with OpenGL: {error}");
        let traced = self.optix.tracer.is_some() && self.optix.wanted.optix_trace;
        self.optix.tracer = None;
        self.optix.failed = Some(error);
        if traced {
            self.pass_ms = 0.0;
            self.restart();
        }
        self.filtered = -1;
    }

    /// The tracer's frame: the same values as the shader's uniforms.
    #[cfg(feature = "studio-optix")]
    fn optix_frame(&self) -> super::optix::Frame {
        let s = self.scene();
        let a = |v: Vec3| [v.x, v.y, v.z];
        let mut f = super::optix::Frame {
            cam_pos: a(s.eye),
            cam_right: a(s.right),
            cam_up: a(s.up),
            cam_forward: a(s.forward),
            tan_half_fov: s.tan_half_fov,
            aperture: s.aperture,
            focus_dist: s.focus_dist,
            bounces: s.bounces,
            seed: self.seed,
            light_count: s.lights.len() as i32,
            sky: a(s.sky),
            backdrop: a(s.backdrop),
            floor: s.floor,
            floor_surface: s.floor_surface,
            varnish: s.varnish,
            ..Default::default()
        };
        for (i, l) in s.lights.iter().enumerate().take(super::optix::MAX_LIGHTS) {
            f.light_c[i] = a(l.centre);
            f.light_u[i] = a(l.u);
            f.light_v[i] = a(l.v);
            f.light_l[i] = a(l.radiance);
            f.light_cdf[i] = s.cdf[i];
            f.light_sun[i] = s.sun[i];
        }
        f
    }

    /// The OpenGL texture of an image of the tracer.
    #[cfg(feature = "studio-optix")]
    fn optix_texture(&self, image: usize) -> glow::Texture {
        let t = self.targets.as_ref().expect("made by resize()");
        t.textures[[RADIANCE, GUIDE, GEOMETRY, FILTER_A][image]]
    }

    /// OptiX's step: as many whole samples as fit in the budget, by the last launch timed
    /// (one until then, 64 at most), then the accumulation into OpenGL's textures.
    #[cfg(feature = "studio-optix")]
    unsafe fn optix_accumulate(&mut self, budget_ms: f64) -> Result<(), String> {
        use super::optix::{GEOMETRY as G, GUIDE as U, RADIANCE as R};
        let frame = self.optix_frame();
        let first = self.samples;
        let left = self.target_samples - first;
        let tracer = self.optix.tracer.as_mut().expect("optix_ready made it");
        if first == 0 {
            tracer.clear()?;
        }
        if let Some(ms) = tracer.sample_ms() {
            self.pass_ms = ms;
        }
        let budget_ms = self.optix.budget_cap.map_or(budget_ms, |cap| budget_ms.min(cap));
        let count = if self.pass_ms > 0.0 {
            ((budget_ms / self.pass_ms) as i32).clamp(1, 64)
        } else {
            1
        }
        .min(left.max(1));
        tracer.trace(&frame, first, count)?;
        // The guides are made of the first 64 samples only.
        if first < 64 {
            self.optix.guides_stale = true;
        }
        if tracer.interop {
            tracer.publish()?;
        } else {
            // Through host memory, a full image costs a copy each way: twenty a second at
            // most, besides the first and the last. What is shown meanwhile stays whole, as
            // each pixel carries its own count of samples.
            let now = std::time::Instant::now();
            let due = first == 0
                || first + count >= self.target_samples
                || self.optix.published.is_none_or(|t| now.duration_since(t).as_millis() >= 50);
            if due {
                let images: &[usize] = if self.optix.guides_stale { &[R, U, G] } else { &[R] };
                let mut host = std::mem::take(&mut self.optix.host);
                for &image in images {
                    let tracer = self.optix.tracer.as_mut().expect("optix_ready made it");
                    tracer.download(image, &mut host)?;
                    self.upload_texture(self.optix_texture(image), &host);
                }
                self.optix.host = host;
                self.optix.guides_stale = false;
                self.optix.published = Some(now);
            }
        }
        self.samples += count;
        self.band = 0;
        Ok(())
    }

    /// OptiX's AI denoiser where the wavelet filter writes: on its own accumulation, or on
    /// OpenGL's brought over first.
    #[cfg(feature = "studio-optix")]
    unsafe fn optix_denoise(&mut self) -> Result<(), String> {
        use super::optix::{DENOISED, GEOMETRY as G, GUIDE as U, RADIANCE as R};
        let gl_traced = !self.backend().optix_trace;
        let interop = self.optix.tracer.as_ref().is_some_and(|t| t.interop);
        let mut host = std::mem::take(&mut self.optix.host);
        if gl_traced {
            if interop {
                self.optix.tracer.as_mut().expect("ready").fetch()?;
            } else {
                for image in [R, U, G] {
                    self.download_texture(self.optix_texture(image), &mut host);
                    self.optix.tracer.as_mut().expect("ready").upload(image, &host)?;
                }
            }
        }
        let tracer = self.optix.tracer.as_mut().expect("ready");
        tracer.denoise()?;
        if !interop {
            tracer.download(DENOISED, &mut host)?;
            self.upload_texture(self.optix_texture(DENOISED), &host);
        }
        self.optix.host = host;
        self.filter_result = FILTER_A;
        self.filtered = self.samples;
        Ok(())
    }

    /// A texture of the traced size from host memory, 4 floats a pixel.
    #[cfg(feature = "studio-optix")]
    unsafe fn upload_texture(&self, texture: glow::Texture, data: &[f32]) {
        let gl = &self.gl;
        debug_assert_eq!(data.len(), (self.width * self.height * 4) as usize);
        gl.bind_texture(glow::TEXTURE_2D, Some(texture));
        gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 4);
        gl.tex_sub_image_2d(
            glow::TEXTURE_2D,
            0,
            0,
            0,
            self.width,
            self.height,
            glow::RGBA,
            glow::FLOAT,
            glow::PixelUnpackData::Slice(Some(bytemuck_f32(data))),
        );
        gl.bind_texture(glow::TEXTURE_2D, None);
    }

    /// A texture of the traced size into host memory, 4 floats a pixel.
    #[cfg(feature = "studio-optix")]
    unsafe fn download_texture(&self, texture: glow::Texture, out: &mut Vec<f32>) {
        let gl = &self.gl;
        out.resize((self.width * self.height * 4) as usize, 0.0);
        // SAFETY: f32 has no padding and any byte pattern written into it is a float.
        let bytes = std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), out.len() * 4);
        gl.bind_texture(glow::TEXTURE_2D, Some(texture));
        gl.pixel_store_i32(glow::PACK_ALIGNMENT, 4);
        gl.get_tex_image(
            glow::TEXTURE_2D,
            0,
            glow::RGBA,
            glow::FLOAT,
            glow::PixelPackData::Slice(Some(bytes)),
        );
        gl.bind_texture(glow::TEXTURE_2D, None);
    }

    /// Waits for the GPU to finish what was asked of it: when nothing else paces the
    /// frames (no swap, no vsync).
    pub fn finish(&self) {
        unsafe { self.gl.finish() };
    }

    /// The image as RGBA, rows top down.
    pub fn read_pixels(&self) -> Vec<u8> {
        let (w, h) = (self.out_width, self.out_height);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        let Some(t) = self.targets.as_ref() else {
            return rgba;
        };
        unsafe {
            let gl = &self.gl;
            let previous = gl.get_parameter_framebuffer(glow::FRAMEBUFFER_BINDING);
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(t.display));
            gl.pixel_store_i32(glow::PACK_ALIGNMENT, 1);
            gl.read_pixels(
                0,
                0,
                w,
                h,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::PixelPackData::Slice(Some(&mut rgba)),
            );
            gl.bind_framebuffer(glow::FRAMEBUFFER, previous);
        }
        let row = (w * 4) as usize;
        for y in 0..(h / 2) as usize {
            let (top, bottom) = rgba.split_at_mut((h as usize - 1 - y) * row);
            top[y * row..(y + 1) * row].swap_with_slice(&mut bottom[..row]);
        }
        rgba
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        // OptiX first: it lets go of the textures it shares before they go.
        #[cfg(feature = "studio-optix")]
        {
            self.optix.tracer = None;
        }
        unsafe {
            let gl = &self.gl;
            for p in [
                self.trace,
                self.prepare,
                self.atrous,
                self.display,
                self.ghost_program,
            ] {
                gl.delete_program(p);
            }
            gl.delete_vertex_array(self.vao);
            for &v in &self.ghost_vaos {
                gl.delete_vertex_array(v);
            }
            for &b in self.ghost_buffers.iter().chain(&self.buffers) {
                gl.delete_buffer(b);
            }
            for &t in &self.buffer_textures {
                gl.delete_texture(t);
            }
            for &q in &self.queries {
                gl.delete_query(q);
            }
            if let Some(t) = self.targets.take() {
                for fbo in [t.accum, t.prepare, t.filter[0], t.filter[1], t.display] {
                    gl.delete_framebuffer(fbo);
                }
                for tex in t.textures {
                    gl.delete_texture(tex);
                }
                gl.delete_renderbuffer(t.ghost_depth);
            }
        }
    }
}

/// The bytes of a float slice, as the buffers take them.
fn bytemuck_f32(data: &[f32]) -> &[u8] {
    // SAFETY: f32 has no padding and every bit pattern is a valid u8; the length is the
    // slice's size in bytes and the alignment of u8 is 1.
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_backend_has_a_name_in_the_order_the_interface_lists_them() {
        let names = ["gl", "optix-denoise", "optix-trace", "optix"];
        for (i, name) in names.iter().enumerate() {
            assert_eq!(Backend::parse(name), Some(Backend::ALL[i]), "{name}");
        }
        assert_eq!(Backend::parse("vulkan"), None);
        assert_eq!(Backend::ALL[0], Backend::default());
        assert!(!Backend::ALL[0].optix() && Backend::ALL[1..].iter().all(|b| b.optix()));
    }

    #[test]
    fn a_tint_laid_over_another_composes_with_it() {
        let mut o = Overlay::default();
        o.add_tint(10, [255, 0, 0, 128]);
        assert_eq!(o.tint[10], [255, 0, 0, 128]);
        o.add_tint(10, [0, 0, 255, 128]);
        let t = o.tint[10];
        assert!(t[3] > 180 && t[2] > t[0] && t[0] > 0, "{t:?}");
        o.add_tint(64, [1, 2, 3, 4]); // off the board: ignored
        o.add_tint(11, [0, 0, 0, 0]);
        assert_eq!(o.tint[11], [0; 4]);
    }
}
