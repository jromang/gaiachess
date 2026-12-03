//! The ways of lighting the board, as photographers light a still life.
//!
//! Coordinates in squares, y up, White at +z, the playing surface at y = 0. Each light's
//! radiance is set for about the same light on the board from the main one, so that one
//! exposure fits them all roughly; each has its own.

use super::camera::Vec3;

/// A light of a studio: a rectangle at `centre`, `width` by `height` squares, facing
/// `target`, its colour a temperature. Or, with `sun` > 0, a sun far away beyond
/// `centre` as seen from `target`, `sun` degrees wide, its radiance then the light it
/// gives a surface facing it.
#[derive(Clone, Copy, Debug)]
pub struct StudioLight {
    pub centre: [f32; 3],
    pub target: [f32; 3],
    pub width: f32,
    pub height: f32,
    pub kelvin: f32,
    pub radiance: f32,
    pub sun: f32,
}

pub const MAX_LIGHTS: usize = 4;

#[derive(Clone, Copy, Debug)]
pub struct Studio {
    /// As the settings keep it.
    pub id: &'static str,
    pub lights: &'static [StudioLight],
    /// The ceiling's colour and radiance.
    pub sky_kelvin: f32,
    pub sky: f32,
    /// The glow of the wall and of the floor away from the board, of the ceiling's
    /// colour: a backdrop lit evenly from hiding.
    pub backdrop: f32,
    /// sRGB, 0 to 255.
    pub floor: [f32; 3],
    /// How much the floor's cloth shows.
    pub weave: f32,
    /// The floor's finish: a satin base under a clear coat.
    pub rough: f32,
    pub coat: f32,
    pub coat_rough: f32,
    pub exposure: f32,
    /// The backdrop as the picture shows it at the studio's own exposure, sRGB: at the
    /// top of the image, halfway down, at the bottom. Measured on renders, for the flat
    /// board to stand on the same ground.
    pub ground: [[u8; 3]; 3],
}

const fn light(
    centre: [f32; 3],
    target: [f32; 3],
    width: f32,
    height: f32,
    kelvin: f32,
    radiance: f32,
) -> StudioLight {
    StudioLight {
        centre,
        target,
        width,
        height,
        kelvin,
        radiance,
        sun: 0.0,
    }
}

pub const STUDIOS: [Studio; 7] = [
    // Three-point lighting: a warm soft box above left, a dim cool fill on the right, a
    // strip behind for the outlines.
    Studio {
        id: "studio",
        lights: &[
            light([-6.5, 7.0, 5.0], [0.0, 0.0, 0.0], 3.0, 3.0, 4800.0, 18.5),
            light([9.0, 6.0, 7.0], [0.0, 0.0, 0.0], 8.0, 8.0, 8000.0, 0.28),
            light([0.0, 4.0, -14.0], [0.0, 0.6, 0.0], 14.0, 2.0, 6800.0, 2.6),
        ],
        sky_kelvin: 7000.0,
        sky: 0.05,
        backdrop: 0.0,
        floor: [34.0, 36.0, 40.0],
        weave: 0.3,
        rough: 0.9,
        coat: 0.0,
        coat_rough: 1.0,
        exposure: 1.3,
        ground: [[17, 15, 16], [26, 22, 20], [40, 34, 30]],
    },
    // Low key: one small tungsten source close, front left, no fill, the light falling
    // off across the board towards Black; a cool kicker behind on the right draws the far
    // edges.
    Studio {
        id: "low_key",
        lights: &[
            light([-5.0, 6.0, 3.0], [0.0, 0.3, 0.0], 1.6, 1.6, 3200.0, 38.0),
            light([7.5, 2.5, -8.0], [0.0, 0.8, 0.0], 0.8, 4.0, 6500.0, 6.0),
        ],
        sky_kelvin: 6500.0,
        sky: 0.004,
        backdrop: 0.0,
        floor: [12.0, 12.0, 13.0],
        weave: 0.2,
        rough: 0.85,
        coat: 0.0,
        coat_rough: 1.0,
        exposure: 1.3,
        ground: [[6, 3, 1], [16, 7, 1], [24, 11, 2]],
    },
    // High key: a white sweep lit evenly all over, a large soft box overhead and two
    // fills: bright, soft, hardly a shadow.
    Studio {
        id: "high_key",
        lights: &[
            light([0.0, 12.0, 2.5], [0.0, 0.0, 0.0], 11.0, 11.0, 5600.0, 2.4),
            light([-11.0, 5.0, 6.0], [0.0, 0.5, 0.0], 6.0, 6.0, 5600.0, 3.5),
            light([11.0, 5.0, 6.0], [0.0, 0.5, 0.0], 6.0, 6.0, 5600.0, 3.5),
        ],
        sky_kelvin: 6000.0,
        sky: 0.8,
        backdrop: 0.6,
        floor: [236.0, 236.0, 234.0],
        weave: 0.08,
        rough: 0.95,
        coat: 0.0,
        coat_rough: 1.0,
        exposure: 0.9,
        ground: [[185, 179, 175], [198, 193, 189], [204, 198, 194]],
    },
    // Showroom: black acrylic that mirrors the board, two tall strip boxes behind on
    // either side for the highlights along the pieces' curves, a soft box above.
    Studio {
        id: "showroom",
        lights: &[
            light([-8.5, 3.5, -6.0], [0.0, 1.0, 0.0], 1.2, 7.0, 6500.0, 9.0),
            light([8.5, 3.5, -6.0], [0.0, 1.0, 0.0], 1.2, 7.0, 6500.0, 9.0),
            light([0.0, 11.0, 4.0], [0.0, 0.0, 0.0], 6.0, 6.0, 5600.0, 2.5),
        ],
        sky_kelvin: 6500.0,
        sky: 0.01,
        backdrop: 0.0,
        floor: [6.0, 6.0, 7.0],
        weave: 0.0,
        rough: 1.0,
        coat: 1.0,
        coat_rough: 0.03,
        exposure: 1.4,
        ground: [[10, 9, 9], [11, 10, 10], [6, 5, 5]],
    },
    // A north window: a tall pane of daylight on the left, a white card on the right
    // giving a little back, the sky's blue in the shadows.
    Studio {
        id: "window",
        lights: &[
            light([-24.0, 7.5, -3.0], [0.0, 1.5, 0.0], 7.0, 9.0, 6500.0, 26.0),
            light([12.0, 3.0, 5.0], [0.0, 0.5, 0.0], 6.0, 5.0, 5000.0, 0.25),
        ],
        sky_kelvin: 9000.0,
        sky: 0.08,
        backdrop: 0.0,
        floor: [96.0, 86.0, 74.0],
        weave: 0.25,
        rough: 0.8,
        coat: 0.0,
        coat_rough: 1.0,
        exposure: 1.35,
        ground: [[53, 44, 38], [87, 75, 68], [74, 64, 57]],
    },
    // Golden hour: a low orange sun, 12 degrees up, raking the board, the pieces' shadows
    // long across it, a blue sky above.
    Studio {
        id: "golden_hour",
        lights: &[StudioLight {
            centre: [-25.0, 6.0, -12.0],
            target: [0.0, 0.0, 0.0],
            width: 0.0,
            height: 0.0,
            kelvin: 3000.0,
            radiance: 4.0,
            sun: 1.5,
        }],
        sky_kelvin: 11000.0,
        sky: 0.12,
        backdrop: 0.0,
        floor: [110.0, 98.0, 84.0],
        weave: 0.2,
        rough: 0.85,
        coat: 0.0,
        coat_rough: 1.0,
        exposure: 1.2,
        ground: [[81, 47, 25], [89, 52, 27], [88, 51, 27]],
    },
    // A tournament hall: one large even panel overhead, neutral, a grey carpet; plain and
    // easy to read.
    Studio {
        id: "hall",
        lights: &[light(
            [0.0, 10.0, 0.0],
            [0.0, 0.0, 0.0],
            16.0,
            16.0,
            4300.0,
            0.55,
        )],
        sky_kelvin: 5000.0,
        sky: 0.25,
        backdrop: 0.0,
        floor: [70.0, 72.0, 76.0],
        weave: 0.45,
        rough: 1.0,
        coat: 0.0,
        coat_rough: 1.0,
        exposure: 1.2,
        ground: [[42, 33, 27], [41, 33, 26], [41, 32, 26]],
    },
];

/// The studio of that id; the first for an unknown one.
pub fn index_of(id: &str) -> usize {
    STUDIOS.iter().position(|s| s.id == id).unwrap_or(0)
}

/// The colour of a black body at that temperature, in linear sRGB of luminance 1: Kim et
/// al.'s fit of the Planckian locus (2002), 1667 K to 25000 K.
pub fn blackbody(kelvin: f32) -> Vec3 {
    let t = f64::from(kelvin).clamp(1667.0, 25000.0);
    let k = 1000.0 / t;
    let x = if t <= 4000.0 {
        -0.2661239 * k * k * k - 0.2343589 * k * k + 0.8776956 * k + 0.179910
    } else {
        -3.0258469 * k * k * k + 2.1070379 * k * k + 0.2226347 * k + 0.240390
    };
    let y = if t <= 2222.0 {
        -1.1063814 * x * x * x - 1.34811020 * x * x + 2.18555832 * x - 0.20219683
    } else if t <= 4000.0 {
        -0.9549476 * x * x * x - 1.37418593 * x * x + 2.09137015 * x - 0.16748867
    } else {
        3.0817580 * x * x * x - 5.87338670 * x * x + 3.75112997 * x - 0.37001483
    };
    let (cx, cz) = (x / y, (1.0 - x - y) / y);
    let r = (3.2406 * cx - 1.5372 - 0.4986 * cz).max(0.0);
    let g = (-0.9689 * cx + 1.8758 + 0.0415 * cz).max(0.0);
    let b = (0.0557 * cx - 0.2040 + 1.0570 * cz).max(0.0);
    let l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    Vec3::new((r / l) as f32, (g / l) as f32, (b / l) as f32)
}

/// An sRGB channel, 0 to 255, as linear light.
pub fn linear(srgb: f32) -> f32 {
    (srgb / 255.0).powf(2.2)
}

/// A small, fixed turn of each piece, as hands leave them: the same for a square every
/// time.
pub fn jitter(square: usize) -> f32 {
    let mut h = (square as u32).wrapping_mul(2654435761);
    h ^= h >> 15;
    h = h.wrapping_mul(2246822519);
    h ^= h >> 13;
    ((h & 0xffff) as f32 / 65535.0 - 0.5) * 0.16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_studio_has_lights_and_an_id_of_its_own() {
        for (i, s) in STUDIOS.iter().enumerate() {
            assert!(!s.lights.is_empty() && s.lights.len() <= MAX_LIGHTS, "{}", s.id);
            assert_eq!(index_of(s.id), i);
        }
        assert_eq!(index_of("no such studio"), 0);
    }

    #[test]
    fn a_black_body_warms_as_it_cools() {
        let warm = blackbody(3000.0);
        let cool = blackbody(9000.0);
        assert!(warm.x > warm.z && cool.z > cool.x);
        let l = 0.2126 * warm.x + 0.7152 * warm.y + 0.0722 * warm.z;
        assert!((l - 1.0).abs() < 1e-4);
    }
}
