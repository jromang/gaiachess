//! The camera's geometry on the processor: the rays the trace shader casts (the same
//! formulas as `trace.frag`'s `main()`), framing the board in a view, and which square is
//! under the pointer. No OpenGL here: the tests run it.

use std::ops::{Add, Mul, Sub};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const fn new(x: f32, y: f32, z: f32) -> Vec3 {
        Vec3 { x, y, z }
    }

    pub fn dot(self, b: Vec3) -> f32 {
        self.x * b.x + self.y * b.y + self.z * b.z
    }

    pub fn cross(self, b: Vec3) -> Vec3 {
        Vec3::new(
            self.y * b.z - self.z * b.y,
            self.z * b.x - self.x * b.z,
            self.x * b.y - self.y * b.x,
        )
    }

    pub fn normalize(self) -> Vec3 {
        let l = self.dot(self).sqrt();
        if l > 0.0 { self * (1.0 / l) } else { self }
    }
}

impl Add for Vec3 {
    type Output = Vec3;
    fn add(self, b: Vec3) -> Vec3 {
        Vec3::new(self.x + b.x, self.y + b.y, self.z + b.z)
    }
}

impl Sub for Vec3 {
    type Output = Vec3;
    fn sub(self, b: Vec3) -> Vec3 {
        Vec3::new(self.x - b.x, self.y - b.y, self.z - b.z)
    }
}

impl Mul<f32> for Vec3 {
    type Output = Vec3;
    fn mul(self, s: f32) -> Vec3 {
        Vec3::new(self.x * s, self.y * s, self.z * s)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    /// Radians around the board, 0 behind White.
    pub yaw: f32,
    /// Radians above the board's plane.
    pub pitch: f32,
    /// Squares from the target.
    pub distance: f32,
    pub target: [f32; 3],
    /// Vertical field of view, radians.
    pub fov_y: f32,
    /// Lens radius in squares; 0: everything sharp.
    pub aperture: f32,
}

impl Default for Camera {
    fn default() -> Camera {
        Camera {
            yaw: 0.0,
            pitch: 0.72,
            distance: 13.0,
            target: [0.0, 0.0, 0.6],
            fov_y: 0.52,
            aperture: 0.0,
        }
    }
}

/// Where the camera is and where it looks, for an image of some width over height.
#[derive(Clone, Copy, Debug)]
pub struct View {
    pub eye: Vec3,
    pub forward: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub tan_half_fov: f32,
    pub aspect: f32,
}

pub fn view_of(c: &Camera, aspect: f32) -> View {
    let target = Vec3::new(c.target[0], c.target[1], c.target[2]);
    let eye = target
        + Vec3::new(
            c.yaw.sin() * c.pitch.cos(),
            c.pitch.sin(),
            c.yaw.cos() * c.pitch.cos(),
        ) * c.distance;
    let forward = (target - eye).normalize();
    let right = forward.cross(Vec3::new(0.0, 1.0, 0.0)).normalize();
    View {
        eye,
        forward,
        right,
        up: right.cross(forward),
        tan_half_fov: (c.fov_y / 2.0).tan(),
        aspect: if aspect > 0.0 { aspect } else { 1.0 },
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Ray {
    pub origin: Vec3,
    /// Of length 1.
    pub dir: Vec3,
}

/// The ray through a point of the image, in normalized coordinates: -1 to 1, y up.
pub fn ray_at(v: &View, x: f32, y: f32) -> Ray {
    let dir = v.forward + v.right * (x * v.tan_half_fov * v.aspect) + v.up * (y * v.tan_half_fov);
    Ray {
        origin: v.eye,
        dir: dir.normalize(),
    }
}

/// A point's place in the image, normalized as [`ray_at`] takes it; `None` behind the
/// camera.
pub fn project(v: &View, point: Vec3) -> Option<[f32; 2]> {
    let d = point - v.eye;
    let far = d.dot(v.forward);
    if far <= 1e-4 {
        return None;
    }
    Some([
        d.dot(v.right) / (far * v.tan_half_fov * v.aspect),
        d.dot(v.up) / (far * v.tan_half_fov),
    ])
}

/// The same projection as a matrix for drawing triangles (OpenGL's clip space,
/// column-major): a point it takes to (x, y, z, w) lands at (x / w, y / w) as
/// [`project`] says; depth from `near` to `far` squares.
pub fn view_projection(v: &View, near: f32, far: f32) -> [f32; 16] {
    let sx = 1.0 / (v.tan_half_fov * v.aspect);
    let sy = 1.0 / v.tan_half_fov;
    let a = (far + near) / (far - near);
    let b = -2.0 * far * near / (far - near);
    let rows = [v.right * sx, v.up * sy, v.forward];
    let axis = |r: usize, c: usize| match c {
        0 => rows[r].x,
        1 => rows[r].y,
        _ => rows[r].z,
    };
    let mut m = [0.0f32; 16];
    // Row r of the matrix: rows[r] . (p - eye); the third row's depth a * w + b.
    for c in 0..3 {
        m[c * 4] = axis(0, c);
        m[c * 4 + 1] = axis(1, c);
        m[c * 4 + 2] = a * axis(2, c);
        m[c * 4 + 3] = axis(2, c);
    }
    m[12] = -rows[0].dot(v.eye);
    m[13] = -rows[1].dot(v.eye);
    m[14] = -a * rows[2].dot(v.eye) + b;
    m[15] = -rows[2].dot(v.eye);
    m
}

/// How high a piece dragged with the pointer floats above the board, in squares.
pub const GHOST_LIFT: f32 = 0.3;

// The board's geometry, in squares (`trace.frag`'s): the playing surface at y = 0, 8
// squares wide, its frame round it.
pub const HALF_BOARD: f32 = 4.0;
pub const FRAME: f32 = 0.62;
pub const THICKNESS: f32 = 0.32;

/// Where the base of a piece dragged along `ray` stands: where the ray reaches
/// [`GHOST_LIFT`] above the board, kept over the board and its frame; `None` for a ray
/// that does not go down to it.
pub fn ghost_at(ray: &Ray) -> Option<[f32; 2]> {
    if ray.dir.y >= -1e-6 {
        return None;
    }
    let t = (GHOST_LIFT - ray.origin.y) / ray.dir.y;
    if t <= 0.0 {
        return None;
    }
    let edge = HALF_BOARD + FRAME * 0.5;
    Some([
        (ray.origin.x + t * ray.dir.x).clamp(-edge, edge),
        (ray.origin.z + t * ray.dir.z).clamp(-edge, edge),
    ])
}

/// The camera moved along its line of sight and its target slid along the board, so
/// that the board, its frame and pieces up to `piece_height` fill the image of that
/// aspect but for `margin` (a fraction of its height) all round. Its yaw, pitch and field
/// of view are kept.
pub fn framed(mut camera: Camera, aspect: f32, piece_height: f32, margin: f32) -> Camera {
    let aspect = if aspect > 0.0 { aspect } else { 1.0 };
    let edge = HALF_BOARD + FRAME;
    let inner = HALF_BOARD - 0.5;
    let mut points = Vec::with_capacity(12);
    for x in [-edge, edge] {
        for z in [-edge, edge] {
            points.push(Vec3::new(x, 0.0, z));
            points.push(Vec3::new(x, -THICKNESS, z));
        }
    }
    if piece_height > 0.0 {
        for x in [-inner, inner] {
            for z in [-inner, inner] {
                points.push(Vec3::new(x, piece_height, z));
            }
        }
    }

    // The room left in the image, as much of it on each side.
    let room_y = (1.0 - 2.0 * margin).max(0.1);
    let room_x = (1.0 - 2.0 * margin / aspect).max(0.1);
    let lift = camera.pitch.sin().max(0.2);
    // Away from the camera, level.
    let along = Vec3::new(-camera.yaw.sin(), 0.0, -camera.yaw.cos());
    for _ in 0..64 {
        let v = view_of(&camera, aspect);
        let (mut x0, mut x1, mut y0, mut y1) = (f32::MAX, -f32::MAX, f32::MAX, -f32::MAX);
        let mut behind = false;
        for &p in &points {
            let Some(q) = project(&v, p) else {
                behind = true;
                break;
            };
            x0 = x0.min(q[0]);
            x1 = x1.max(q[0]);
            y0 = y0.min(q[1]);
            y1 = y1.max(q[1]);
        }
        if behind {
            camera.distance = (camera.distance * 1.5).min(200.0);
            continue;
        }
        // Centred: the target slid across and along the board; then nearer or farther
        // for the size.
        let (cx, cy) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0);
        let h = camera.distance * v.tan_half_fov;
        let t = Vec3::new(camera.target[0], camera.target[1], camera.target[2])
            + v.right * (cx * h * aspect)
            + along * (cy * h / lift);
        camera.target = [t.x, t.y, t.z];
        let ratio = ((y1 - y0) / 2.0 / room_y).max((x1 - x0) / 2.0 / room_x);
        camera.distance = (camera.distance * ratio).clamp(1.0, 200.0);
        if (ratio - 1.0).abs() < 1e-4 && cx.abs() < 1e-4 && cy.abs() < 1e-4 {
            break;
        }
    }
    camera
}

/// The centre of a square on the playing surface (0 = a1 ... 63 = h8): White at +z, the
/// a-file at -x.
pub fn square_centre(square: usize) -> Vec3 {
    debug_assert!(square < 64);
    let (file, rank) = (square % 8, square / 8);
    Vec3::new(file as f32 - 3.5, 0.0, 3.5 - rank as f32)
}

/// The slices of a piece's height its profile has.
pub const PROFILE_SLICES: usize = 48;

/// The bounding cylinder of a piece standing on its square, and its profile.
#[derive(Clone, Debug, Default)]
pub struct PieceShape {
    pub radius: f32,
    pub height: f32,
    /// Its radius in each of [`PROFILE_SLICES`] slices of its height, from the base: how
    /// far from its axis its surface gets there. A ray meets the piece where it meets
    /// this stack of thin cylinders, so that the neck of a pawn or the space beside a
    /// king's cross is not taken for the piece. Empty: the bounding cylinder.
    pub profile: Vec<f32>,
}

/// A piece standing on a square, as the renderer places it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlacedPiece {
    /// 0 = a1 ... 63 = h8.
    pub square: usize,
    pub kind: super::pieces::Kind,
    pub black: bool,
}

/// Where a ray enters a standing cylinder of radius r from y0 to y1 round (cx, cz), by
/// its side, its top or its bottom; infinity if it does not.
fn enter_band(ray: &Ray, cx: f32, cz: f32, r: f32, y0: f32, y1: f32) -> f32 {
    let mut best = f32::INFINITY;
    let (ox, oz) = (ray.origin.x - cx, ray.origin.z - cz);
    let a = ray.dir.x * ray.dir.x + ray.dir.z * ray.dir.z;
    if a > 1e-9 {
        let b = ox * ray.dir.x + oz * ray.dir.z;
        let c = ox * ox + oz * oz - r * r;
        let disc = b * b - a * c;
        if disc >= 0.0 {
            let t = (-b - disc.sqrt()) / a;
            let y = ray.origin.y + t * ray.dir.y;
            if t > 0.0 && y >= y0 && y <= y1 {
                best = t;
            }
        }
    }
    if ray.dir.y.abs() > 1e-9 {
        for y in [y0, y1] {
            let t = (y - ray.origin.y) / ray.dir.y;
            let (x, z) = (ox + t * ray.dir.x, oz + t * ray.dir.z);
            if t > 0.0 && x * x + z * z <= r * r {
                best = best.min(t);
            }
        }
    }
    best
}

/// Where a ray enters a piece standing on (cx, cz): its bounding cylinder first, then the
/// slices of its profile.
fn enter_piece(ray: &Ray, cx: f32, cz: f32, shape: &PieceShape) -> f32 {
    let bound = enter_band(ray, cx, cz, shape.radius, 0.0, shape.height);
    if shape.profile.is_empty() || bound.is_infinite() {
        return bound;
    }
    let slices = shape.profile.len() as f32;
    let mut best = f32::INFINITY;
    for (i, &r) in shape.profile.iter().enumerate() {
        if r <= 0.0 {
            continue;
        }
        let y0 = shape.height * i as f32 / slices;
        let y1 = shape.height * (i + 1) as f32 / slices;
        best = best.min(enter_band(ray, cx, cz, r, y0, y1));
    }
    best
}

/// The square a ray points at: the nearest piece it meets (its profile, or its bounding
/// cylinder), else the square of the playing surface it reaches; `None` off the board.
/// `shapes` in the order of `Kind`.
pub fn square_at(ray: &Ray, pieces: &[PlacedPiece], shapes: &[PieceShape]) -> Option<usize> {
    let mut nearest = f32::INFINITY;
    let mut square = None;
    for p in pieces {
        let Some(shape) = shapes.get(p.kind.index()) else {
            continue;
        };
        if p.square > 63 {
            continue;
        }
        let c = square_centre(p.square);
        let t = enter_piece(ray, c.x, c.z, shape);
        if t < nearest {
            nearest = t;
            square = Some(p.square);
        }
    }
    if square.is_some() {
        return square;
    }
    if ray.dir.y >= -1e-9 {
        return None;
    }
    let t = -ray.origin.y / ray.dir.y;
    if t <= 0.0 {
        return None;
    }
    let (x, z) = (ray.origin.x + t * ray.dir.x, ray.origin.z + t * ray.dir.z);
    let file = (x + HALF_BOARD).floor();
    let rank = (HALF_BOARD - z).floor();
    if !(0.0..8.0).contains(&file) || !(0.0..8.0).contains(&rank) {
        return None;
    }
    Some(rank as usize * 8 + file as usize)
}

/// The profile of a mesh standing on y = 0, `height` tall (see [`PieceShape::profile`]):
/// each triangle clipped to each slice it crosses, its farthest point from the axis
/// there. Whichever way the piece is turned, it is the same.
pub fn profile_of(positions: &[f32], indices: &[u32], height: f32) -> Vec<f32> {
    let mut profile = vec![0.0f32; PROFILE_SLICES];
    if height <= 0.0 {
        return profile;
    }
    let vertices = positions.len() / 3;
    let slice = height / PROFILE_SLICES as f32;
    for tri_indices in indices.chunks_exact(3) {
        if tri_indices.iter().any(|&v| v as usize >= vertices) {
            continue;
        }
        let tri: Vec<Vec3> = tri_indices
            .iter()
            .map(|&v| {
                let v = v as usize;
                Vec3::new(positions[3 * v], positions[3 * v + 1], positions[3 * v + 2])
            })
            .collect();
        let low = tri.iter().map(|p| p.y).fold(f32::MAX, f32::min);
        let high = tri.iter().map(|p| p.y).fold(-f32::MAX, f32::max);
        let last_slice = PROFILE_SLICES as i32 - 1;
        let first = ((low / slice).floor() as i32).clamp(0, last_slice);
        let last = ((high / slice).floor() as i32).clamp(0, last_slice);
        for s in first..=last {
            // The triangle clipped to the slice (above y0, then below y1): the farthest
            // of its corners from the axis is the farthest of its points, the distance
            // to the axis being convex.
            let (y0, y1) = (s as f32 * slice, (s + 1) as f32 * slice);
            let mut polygon = tri.clone();
            for side in 0..2 {
                let inside = |p: &Vec3| if side == 0 { p.y >= y0 } else { p.y <= y1 };
                let y = if side == 0 { y0 } else { y1 };
                let mut kept = Vec::with_capacity(polygon.len() + 1);
                for k in 0..polygon.len() {
                    let (a, b) = (polygon[k], polygon[(k + 1) % polygon.len()]);
                    if inside(&a) {
                        kept.push(a);
                    }
                    if inside(&a) != inside(&b) {
                        kept.push(a + (b - a) * ((y - a.y) / (b.y - a.y)));
                    }
                }
                polygon = kept;
            }
            let entry = &mut profile[s as usize];
            for p in &polygon {
                *entry = entry.max((p.x * p.x + p.z * p.z).sqrt());
            }
        }
    }
    profile
}

#[cfg(test)]
mod tests {
    use super::super::pieces::Kind;
    use super::*;
    use std::f32::consts::PI;

    fn approx(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps * b.abs().max(1.0)
    }

    /// The shapes as bounding cylinders of the real pieces' sizes, roughly.
    fn shapes() -> Vec<PieceShape> {
        [
            (0.30, 0.95),
            (0.32, 1.20),
            (0.30, 1.30),
            (0.32, 1.05),
            (0.34, 1.50),
            (0.35, 1.65),
        ]
        .iter()
        .map(|&(radius, height)| PieceShape {
            radius,
            height,
            profile: Vec::new(),
        })
        .collect()
    }

    fn placed(square: usize, kind: Kind, black: bool) -> PlacedPiece {
        PlacedPiece {
            square,
            kind,
            black,
        }
    }

    #[test]
    fn the_cameras_rays_and_the_points_they_show_agree() {
        let c = Camera {
            yaw: 0.0,
            pitch: 0.9,
            distance: 15.0,
            target: [0.0; 3],
            ..Camera::default()
        };
        let v = view_of(&c, 1.5);
        assert!(v.eye.z > 0.0 && v.eye.y > 0.0 && v.eye.x.abs() < 1e-4);
        assert!(v.forward.dot(v.right).abs() < 1e-5);
        assert!(v.forward.dot(v.up).abs() < 1e-5);
        assert!(v.right.x > 0.99, "the h-file on the right");
        for (x, y) in [(0.0, 0.0), (0.5, -0.3), (-0.9, 0.8), (1.0, 1.0)] {
            let r = ray_at(&v, x, y);
            assert!((r.dir.dot(r.dir) - 1.0).abs() < 1e-5);
            let back = project(&v, r.origin + r.dir * 7.0).expect("in front");
            assert!(approx(back[0], x, 1e-4) && approx(back[1], y, 1e-4));
        }
        assert!(project(&v, v.eye - v.forward).is_none(), "behind the camera");
    }

    #[test]
    fn framed_the_board_and_its_pieces_fill_the_image_centred_from_any_side_and_height() {
        for yaw in [0.0, PI, 0.7, -2.0] {
            for pitch in [0.3, 0.95, 1.5] {
                for aspect in [1.0, 1.6] {
                    let c = Camera {
                        yaw,
                        pitch,
                        distance: 40.0,
                        ..Camera::default()
                    };
                    let (margin, height) = (0.03, 1.6);
                    let f = framed(c, aspect, height, margin);
                    assert_eq!((f.yaw, f.pitch), (yaw, pitch));
                    assert_eq!(f.target[1], c.target[1], "the target slides along the board");
                    let v = view_of(&f, aspect);
                    let edge = HALF_BOARD + FRAME;
                    let (mut x0, mut x1, mut y0, mut y1) = (9.0f32, -9.0f32, 9.0f32, -9.0f32);
                    for p in [
                        Vec3::new(-edge, 0.0, -edge),
                        Vec3::new(edge, 0.0, -edge),
                        Vec3::new(-edge, 0.0, edge),
                        Vec3::new(edge, 0.0, edge),
                        Vec3::new(-edge, -THICKNESS, edge),
                        Vec3::new(edge, -THICKNESS, edge),
                        Vec3::new(-edge, -THICKNESS, -edge),
                        Vec3::new(edge, -THICKNESS, -edge),
                        Vec3::new(-3.5, height, -3.5),
                        Vec3::new(3.5, height, 3.5),
                        Vec3::new(-3.5, height, 3.5),
                        Vec3::new(3.5, height, -3.5),
                    ] {
                        let q = project(&v, p).expect("in front");
                        x0 = x0.min(q[0]);
                        x1 = x1.max(q[0]);
                        y0 = y0.min(q[1]);
                        y1 = y1.max(q[1]);
                    }
                    let room_y = 1.0 - 2.0 * margin;
                    let room_x = 1.0 - 2.0 * margin / aspect;
                    assert!(x1 <= room_x + 1e-3 && y1 <= room_y + 1e-3);
                    let fill = ((x1 - x0) / 2.0 / room_x).max((y1 - y0) / 2.0 / room_y);
                    assert!(approx(fill, 1.0, 1e-3), "{yaw} {pitch} {aspect}: {fill}");
                    assert!((x0 + x1).abs() < 2e-3 && (y0 + y1).abs() < 2e-3);
                }
            }
        }
    }

    #[test]
    fn the_square_under_the_pointer_a_piece_before_the_board_behind_it() {
        let shapes = shapes();
        for yaw in [0.0, PI, 0.6] {
            let c = framed(
                Camera {
                    yaw,
                    pitch: 0.95,
                    ..Camera::default()
                },
                1.0,
                1.65,
                0.03,
            );
            let v = view_of(&c, 1.0);
            let at = |p: Vec3| {
                let q = project(&v, p).expect("in front");
                ray_at(&v, q[0], q[1])
            };
            for square in 0..64 {
                let centre = square_centre(square);
                assert_eq!(square_at(&at(centre), &[], &shapes), Some(square));
                let corner = centre + Vec3::new(0.4, 0.0, -0.4);
                assert_eq!(square_at(&at(corner), &[], &shapes), Some(square));
            }
            assert_eq!(square_at(&at(Vec3::new(4.3, 0.0, 0.0)), &[], &shapes), None);
            assert_eq!(square_at(&ray_at(&v, 0.0, 5.0), &[], &shapes), None);

            let pieces = [placed(4, Kind::King, false), placed(59, Kind::Queen, true)];
            let head = square_centre(4) + Vec3::new(0.0, 1.4, 0.0);
            assert_eq!(square_at(&at(head), &pieces, &shapes), Some(4));
            let head = square_centre(59) + Vec3::new(0.0, 1.2, 0.0);
            assert_eq!(square_at(&at(head), &pieces, &shapes), Some(59));
            assert_eq!(square_at(&at(square_centre(36)), &pieces, &shapes), Some(36));
        }
        // Seen from White, the e2 square's far half lies behind a king on e1.
        let c = framed(
            Camera {
                pitch: 0.5,
                ..Camera::default()
            },
            1.0,
            1.65,
            0.03,
        );
        let v = view_of(&c, 1.0);
        let q = project(&v, square_centre(12) + Vec3::new(0.0, 0.0, -0.45)).unwrap();
        let r = ray_at(&v, q[0], q[1]);
        assert_eq!(square_at(&r, &[], &shapes), Some(12));
        assert_eq!(
            square_at(&r, &[placed(4, Kind::King, false)], &shapes),
            Some(4)
        );
    }

    #[test]
    fn a_pieces_profile_follows_its_surface_and_a_ray_beside_its_neck_passes_it() {
        // A pawn of two parts: a base 0.3 from the axis up to 0.1, a column 0.1 from it
        // up to 0.8, each a quad facing +x.
        let positions = [
            0.3, 0.0, 0.0, 0.3, 0.1, 0.0, 0.0, 0.1, 0.3, 0.0, 0.0, 0.3, //
            0.1, 0.1, 0.0, 0.1, 0.8, 0.0, 0.0, 0.8, 0.1, 0.0, 0.1, 0.1,
        ];
        let indices = [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7, 99, 0, 1]; // a bad index skipped
        let profile = profile_of(&positions, &indices, 0.8);
        assert_eq!(profile.len(), PROFILE_SLICES);
        let at_height = |y: f32| profile[(y / 0.8 * PROFILE_SLICES as f32) as usize];
        assert!(approx(at_height(0.05), 0.3, 1e-4));
        assert!(approx(at_height(0.5), 0.1, 1e-4));
        assert!(approx(at_height(0.79), 0.1, 1e-4));

        let c = framed(
            Camera {
                pitch: 0.5,
                ..Camera::default()
            },
            1.0,
            1.65,
            0.03,
        );
        let v = view_of(&c, 1.0);
        let at = |p: Vec3| {
            let q = project(&v, p).unwrap();
            ray_at(&v, q[0], q[1])
        };
        let pawn = [placed(28, Kind::Pawn, false)];
        let cylinder = [PieceShape {
            radius: 0.3,
            height: 0.8,
            profile: Vec::new(),
        }];
        let profiled = [PieceShape {
            radius: 0.3,
            height: 0.8,
            profile: profile.clone(),
        }];
        let beside = square_centre(28) + Vec3::new(0.2, 0.5, 0.0);
        assert_eq!(square_at(&at(beside), &pawn, &cylinder), Some(28));
        assert_ne!(square_at(&at(beside), &pawn, &profiled), Some(28));
        let column = square_centre(28) + Vec3::new(0.05, 0.5, 0.0);
        assert_eq!(square_at(&at(column), &pawn, &profiled), Some(28));
        let base = square_centre(28) + Vec3::new(0.25, 0.05, 0.0);
        assert_eq!(square_at(&at(base), &pawn, &profiled), Some(28));
    }

    #[test]
    fn the_ghosts_matrix_agrees_with_the_rays_and_the_ghost_stands_under_the_pointer() {
        for yaw in [0.0, PI, 0.6] {
            let c = framed(
                Camera {
                    yaw,
                    pitch: 0.8,
                    ..Camera::default()
                },
                1.3,
                1.65,
                0.03,
            );
            let v = view_of(&c, 1.3);
            let m = view_projection(&v, 0.05, 100.0);
            for p in [
                square_centre(0),
                square_centre(63),
                square_centre(36) + Vec3::new(0.2, 1.4, -0.3),
                Vec3::new(4.5, 0.0, -4.5),
            ] {
                let q = project(&v, p).unwrap();
                let clip: Vec<f32> = (0..4)
                    .map(|r| m[r] * p.x + m[4 + r] * p.y + m[8 + r] * p.z + m[12 + r])
                    .collect();
                assert!(clip[3] > 0.0);
                assert!(approx(clip[0] / clip[3], q[0], 1e-4));
                assert!(approx(clip[1] / clip[3], q[1], 1e-4));
                assert!((clip[2] / clip[3]).abs() < 1.0);
            }
            let base = square_centre(28) + Vec3::new(0.1, GHOST_LIFT, 0.2);
            let q = project(&v, base).unwrap();
            let at = ghost_at(&ray_at(&v, q[0], q[1])).unwrap();
            assert!(approx(at[0], base.x, 1e-3) && approx(at[1], base.z, 1e-3));
            let off = ghost_at(&ray_at(&v, 3.0, -0.2)).unwrap();
            assert!(off[0].abs() <= HALF_BOARD + FRAME);
            assert!(ghost_at(&ray_at(&v, 0.0, 5.0)).is_none());
        }
    }
}
