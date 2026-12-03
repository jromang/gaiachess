// The 3D board's path tracer for OptiX: shaders/trace.frag ported to CUDA, the same scene, materials, lights and
// samples, line for line. Only the pieces change hands: the RT cores find them through an instance hierarchy (one
// geometry per mesh, one instance per piece) where the shader walks the squares and its own BVH. The studio, the
// board and the lights stay analytic, intersected here as there.
//
// Each launch adds `samples` samples of every pixel to the three accumulation images, as the shader's additive
// blending does: radiance and 1; the first hit's albedo (the first GUIDE_SAMPLES only) and the luminance squared; the
// first hit's normal and distance (the first GUIDE_SAMPLES only).

#include <optix.h>

#include "glsl.h"
#include "launch.h"

extern "C" {
__constant__ Launch params;
}

constexpr float PI     = 3.14159265358979f;
constexpr float INF    = 1e30f;
constexpr float EPS    = 2e-4f;
constexpr float HALF   = 4.0f;    // half the playing surface
constexpr float FRAME  = 0.62f;   // width of the frame round it
constexpr float THICK  = 0.32f;   // the board's thickness: the table is at y = -THICK
constexpr float STRING = 0.035f;  // the light inlay between the squares and the frame

constexpr float ROOM_R    = 36.0f;  // the studio's wall radius
constexpr float ROOM_COVE = 12.0f;  // the radius of its curves
constexpr float ROOM_H    = 30.0f;  // floor to ceiling

constexpr int MAT_ROOM = 1, MAT_BOARD = 2, MAT_PIECE = 3, MAT_LIGHT = 4;
constexpr int GUIDE_SAMPLES = 64;

// No piece hit, in the instance payload.
constexpr unsigned NO_PIECE = 0xffffffffu;

// What one sample of a pixel carries along its path: its numbers, and the first hit for the denoiser.
struct Path {
    unsigned pixelSeed;
    int sample;
    vec3 albedo, normal;
    float depth;
};

// ---------------------------------------------------------------------------------------------------------------
// The frame's values, as the shader's uniforms

GLSL const GaiaFrame& F() { return params.frame; }
GLSL vec3 lightC(int i) { return load3(F().light_c[i]); }
GLSL vec3 lightU(int i) { return load3(F().light_u[i]); }
GLSL vec3 lightV(int i) { return load3(F().light_v[i]); }
GLSL vec3 lightL(int i) { return load3(F().light_l[i]); }

// ---------------------------------------------------------------------------------------------------------------
// Random numbers

GLSL unsigned pcg(unsigned v) {
    unsigned state = v * 747796405u + 2891336453u;
    unsigned word  = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// trace.frag's Sobol directions (Joe and Kuo, new-joe-kuo-6.21201), 16 bits.
__constant__ unsigned SOBOL1[16] = {0x80000000u, 0xc0000000u, 0xa0000000u, 0xf0000000u, 0x88000000u, 0xcc000000u,
                                    0xaa000000u, 0xff000000u, 0x80800000u, 0xc0c00000u, 0xa0a00000u, 0xf0f00000u,
                                    0x88880000u, 0xcccc0000u, 0xaaaa0000u, 0xffff0000u};
__constant__ unsigned SOBOL2[16] = {0x80000000u, 0xc0000000u, 0x60000000u, 0x90000000u, 0xe8000000u, 0x5c000000u,
                                    0x8e000000u, 0xc5000000u, 0x68800000u, 0x9cc00000u, 0xee600000u, 0x55900000u,
                                    0x80680000u, 0xc09c0000u, 0x60ee0000u, 0x90550000u};
__constant__ unsigned SOBOL3[16] = {0x80000000u, 0xc0000000u, 0x20000000u, 0x50000000u, 0xf8000000u, 0x74000000u,
                                    0xa2000000u, 0x93000000u, 0xd8800000u, 0x25400000u, 0x59e00000u, 0xe6d00000u,
                                    0x78080000u, 0xb40c0000u, 0x82020000u, 0xc3050000u};

GLSL unsigned owenHash(unsigned x, unsigned seed) {
    x ^= x * 0x3d20adeau;
    x += seed;
    x *= (seed >> 16u) | 1u;
    x ^= x * 0x05526c56u;
    x ^= x * 0x53a22864u;
    return x;
}
GLSL unsigned owenScramble(unsigned x, unsigned seed) { return __brev(owenHash(__brev(x), seed)); }

// The set of four numbers `set` of this pixel's sample.
GLSL vec4 sample4(int set, const Path& path) {
    unsigned seed  = pcg(path.pixelSeed + unsigned(set) * 0x9e3779b9u);
    unsigned index = __brev(owenHash(__brev(unsigned(path.sample)), seed) & 0xffff0000u);
    unsigned x = __brev(index), y = 0u, z = 0u, w = 0u;
#pragma unroll
    for (int b = 0; b < 16; ++b) {
        if ((index & (1u << unsigned(b))) != 0u) {
            y ^= SOBOL1[b];
            z ^= SOBOL2[b];
            w ^= SOBOL3[b];
        }
    }
    x = owenScramble(x, pcg(seed ^ 0x68bc21ebu));
    y = owenScramble(y, pcg(seed ^ 0x02e5be93u));
    z = owenScramble(z, pcg(seed ^ 0x967a889bu));
    w = owenScramble(w, pcg(seed ^ 0x1b56c4e9u));
    return vec4(float(x >> 8u), float(y >> 8u), float(z >> 8u), float(w >> 8u)) * (1.0f / 16777216.0f);
}

// The hardware sine, as GLSL's: the wood's rings hang on these digits.
GLSL float hash1(float n) { return fract(__sinf(n * 12.9898f) * 43758.5453f); }
GLSL float hash3(vec3 p) {
    p = fract(p * 0.3183099f + 0.1f);
    p *= 17.0f;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}
GLSL float noise(vec3 x) {
    vec3 i = floor(x), f = fract(x);
    f      = f * f * (3.0f - 2.0f * f);
    return mix(mix(mix(hash3(i + vec3(0, 0, 0)), hash3(i + vec3(1, 0, 0)), f.x),
                   mix(hash3(i + vec3(0, 1, 0)), hash3(i + vec3(1, 1, 0)), f.x), f.y),
               mix(mix(hash3(i + vec3(0, 0, 1)), hash3(i + vec3(1, 0, 1)), f.x),
                   mix(hash3(i + vec3(0, 1, 1)), hash3(i + vec3(1, 1, 1)), f.x), f.y),
               f.z);
}
GLSL float fbm(vec3 p) {
    float s = 0.0f, a = 0.5f;
    for (int i = 0; i < 4; ++i) {
        s += a * noise(p);
        p = p * 2.03f + 17.1f;
        a *= 0.5f;
    }
    return s;
}

GLSL vec3 srgb(vec3 c) { return pow(c / 255.0f, vec3(2.2f)); }

// ---------------------------------------------------------------------------------------------------------------
// Intersections

GLSL vec3 safeInverse(vec3 d) {
    return 1.0f / vec3(fabsf(d.x) > 1e-9f ? d.x : 1e-9f, fabsf(d.y) > 1e-9f ? d.y : 1e-9f,
                       fabsf(d.z) > 1e-9f ? d.z : 1e-9f);
}

struct Hit {
    float t;
    int mat;
    int id;      // the piece, or the light
    vec3 n;      // shading normal, world
    vec3 ng;     // geometric normal, world
    vec3 local;  // position in the piece's own space
};

// The board: a box from the table up to y = 0, of half width HALF + FRAME.
GLSL bool boardBox(vec3 ro, vec3 inv, float tmax, float& t, vec3& n) {
    vec3 lo = vec3(-HALF - FRAME, -THICK, -HALF - FRAME), hi = vec3(HALF + FRAME, 0.0f, HALF + FRAME);
    vec3 t0 = (lo - ro) * inv, t1 = (hi - ro) * inv;
    vec3 tn = min(t0, t1), tf = max(t0, t1);
    float a = fmaxf(fmaxf(tn.x, tn.y), tn.z);
    float b = fminf(fminf(tf.x, tf.y), tf.z);
    if (a > b || a < EPS || a >= tmax) return false;
    t = a;
    n = a == tn.x ? vec3(-sign(inv.x), 0, 0) : a == tn.y ? vec3(0, -sign(inv.y), 0) : vec3(0, 0, -sign(inv.z));
    return true;
}

// The studio, a surface of revolution round y: positive inside, the distance to its surface.
GLSL float roomDist(vec3 p) {
    vec2 q = vec2(length(vec2(p.x, p.z)), p.y - (-THICK + 0.5f * ROOM_H));
    vec2 d = abs(q) - vec2(ROOM_R - ROOM_COVE, 0.5f * ROOM_H - ROOM_COVE);
    return ROOM_COVE - length(max(d, 0.0f)) - fminf(fmaxf(d.x, d.y), 0.0f);
}

// Its normal at p, inwards.
GLSL vec3 roomNormal(vec3 p) {
    float r = length(vec2(p.x, p.z));
    vec2 q  = vec2(r, p.y - (-THICK + 0.5f * ROOM_H));
    vec2 d  = abs(q) - vec2(ROOM_R - ROOM_COVE, 0.5f * ROOM_H - ROOM_COVE);
    vec2 g  = (d.x > 0.0f && d.y > 0.0f) ? normalize(d) : (d.x > d.y ? vec2(1.0f, 0.0f) : vec2(0.0f, 1.0f));
    g.y *= sign(q.y);
    vec2 radial = r > 1e-6f ? vec2(p.x, p.z) / r : vec2(1.0f, 0.0f);
    return -vec3(radial.x * g.x, g.y, radial.y * g.x);
}

// Where a ray from inside leaves the studio (trace.frag's roomHit).
GLSL bool roomHit(vec3 ro, vec3 rd, float& t, vec3& n) {
    const float y0 = -THICK, y1 = -THICK + ROOM_H, flatR = ROOM_R - ROOM_COVE;
    t = INF;
    n = vec3(0.0f, 1.0f, 0.0f);
    if (roomDist(ro) < -0.01f) return false;  // a camera outside sees nothing of it
    if (fabsf(rd.y) > 1e-9f) {
        float tp = ((rd.y < 0.0f ? y0 : y1) - ro.y) / rd.y;
        vec2 q   = vec2(ro.x, ro.z) + vec2(rd.x, rd.z) * tp;
        if (tp > EPS && dot(q, q) <= flatR * flatR) {
            t = tp;
            n = vec3(0.0f, rd.y < 0.0f ? 1.0f : -1.0f, 0.0f);
            return true;
        }
    }
    vec2 rxz = vec2(ro.x, ro.z), dxz = vec2(rd.x, rd.z);
    float a = dot(dxz, dxz), b = dot(rxz, dxz), r2 = dot(rxz, rxz);
    float tm = 0.0f;
    if (a > 1e-12f) {
        float disc = b * b - a * (r2 - ROOM_R * ROOM_R);
        if (disc >= 0.0f) {
            float tw = (-b + sqrtf(disc)) / a;
            float y  = ro.y + rd.y * tw;
            if (tw > EPS && y >= y0 + ROOM_COVE && y <= y1 - ROOM_COVE) {
                vec2 q = rxz + dxz * tw;
                t      = tw;
                n      = vec3(-q.x, 0.0f, -q.y) / ROOM_R;
                return true;
            }
        }
        if (r2 < flatR * flatR) tm = (-b + sqrtf(b * b - a * (r2 - flatR * flatR))) / a;
    }
    for (int i = 0; i < 96; ++i) {
        float d = roomDist(ro + rd * tm);
        if (fabsf(d) < 1e-4f + 1e-4f * tm && tm > 1e-3f) break;
        tm += fmaxf(d, 2e-4f);
    }
    t = tm;
    n = roomNormal(ro + rd * tm);
    return true;
}

// Only the side that shines is there.
GLSL bool lightHit(int i, vec3 ro, vec3 rd, float tmax, float& t) {
    vec3 n   = normalize(cross(lightU(i), lightV(i)));
    float dn = dot(rd, n);
    if (dn > -1e-6f) return false;
    t = dot(lightC(i) - ro, n) / dn;
    if (t < EPS || t >= tmax) return false;
    vec3 q  = ro + rd * t - lightC(i);
    float u = dot(q, lightU(i)) / dot(lightU(i), lightU(i));
    float v = dot(q, lightV(i)) / dot(lightV(i), lightV(i));
    return fabsf(u) <= 0.5f && fabsf(v) <= 0.5f;
}

// The nearest piece nearer than tBest, by the RT cores; its index, triangle and barycentrics.
struct PieceHit {
    int piece;
    unsigned prim;
    float u, v;
};

GLSL bool piecesHit(vec3 ro, vec3 rd, float& tBest, PieceHit& hit) {
    if (params.scene == 0) return false;
    unsigned p0 = 0u, p1 = 0u, p2 = NO_PIECE, p3 = 0u, p4 = 0u;
    optixTrace(params.scene, f3(ro), f3(rd), 0.0f, tBest, 0.0f, OptixVisibilityMask(255),
               OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0, p0, p1, p2, p3, p4);
    if (p2 == NO_PIECE) return false;
    tBest     = __uint_as_float(p0);
    hit.piece = int(p2);
    hit.prim  = p1;
    hit.u     = __uint_as_float(p3);
    hit.v     = __uint_as_float(p4);
    return true;
}

// Whether any piece lies between ro and tmax along rd: the first hit ends the search.
GLSL bool piecesOccluded(vec3 ro, vec3 rd, float tmax) {
    if (params.scene == 0) return false;
    unsigned p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u;  // a hit, unless the miss program says otherwise
    optixTrace(params.scene, f3(ro), f3(rd), 0.0f, tmax, 0.0f, OptixVisibilityMask(255),
               OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,
               0, 1, 0, p0, p1, p2, p3, p4);
    return p2 != NO_PIECE;
}

GLSL bool intersect(vec3 ro, vec3 rd, bool lights, Hit& h) {
    h.t      = INF;
    h.mat    = 0;
    h.id     = 0;
    vec3 inv = safeInverse(rd);

    float tr;
    vec3 nr;
    if (roomHit(ro, rd, tr, nr)) h.t = tr, h.mat = MAT_ROOM, h.n = h.ng = nr;
    float tb;
    vec3 nb;
    if (boardBox(ro, inv, h.t, tb, nb)) h.t = tb, h.mat = MAT_BOARD, h.n = h.ng = nb;

    if (lights) {
        for (int i = 0; i < F().light_count; ++i) {
            float tl;
            if (F().light_sun[i] == 0.0f && lightHit(i, ro, rd, h.t, tl)) h.t = tl, h.mat = MAT_LIGHT, h.id = i;
        }
    }

    PieceHit ph;
    float t = h.t;
    if (piecesHit(ro, rd, t, ph)) {
        const GaiaPiece& piece = params.pieces[ph.piece];
        const int kind         = piece.kind;
        const unsigned* corner = params.indices[kind] + 3u * ph.prim;
        const float* P         = params.positions[kind];
        const float* N         = params.normals[kind];
        vec3 v0 = load3(P + 3u * corner[0]), v1 = load3(P + 3u * corner[1]), v2 = load3(P + 3u * corner[2]);
        vec3 n0 = load3(N + 3u * corner[0]), n1 = load3(N + 3u * corner[1]), n2 = load3(N + 3u * corner[2]);
        vec3 n  = normalize(n0 * (1.0f - ph.u - ph.v) + n1 * ph.u + n2 * ph.v);
        vec3 ng = normalize(cross(v1 - v0, v2 - v0));
        // From the piece's space to the world: the turn round y.
        float c = piece.cos, s = piece.sin;
        h.n     = vec3(c * n.x - s * n.z, n.y, s * n.x + c * n.z);
        h.ng    = vec3(c * ng.x - s * ng.z, ng.y, s * ng.x + c * ng.z);
        h.mat   = MAT_PIECE;
        h.id    = ph.piece;
        h.t     = t;
        vec3 q  = ro + rd * t - vec3(piece.x, 0.0f, piece.z);
        h.local = vec3(c * q.x + s * q.z, q.y, -s * q.x + c * q.z);
    }
    return h.mat != 0;
}

GLSL bool occluded(vec3 ro, vec3 rd, float tmax) {
    vec3 inv = safeInverse(rd);
    float tb;
    vec3 nb;
    if (boardBox(ro, inv, tmax, tb, nb)) return true;
    return piecesOccluded(ro, rd, tmax);
}

// ---------------------------------------------------------------------------------------------------------------
// Materials

struct Material {
    vec3 albedo;
    float rough;
    float coat;
    float coatRough;
};

GLSL vec3 wood(float along, float across, float seed, vec3 early, vec3 late, float rings, float contrast,
               float& figure) {
    float depth = 1.2f + 3.0f * hash1(seed);
    float off   = (hash1(seed + 3.1f) - 0.5f) * 6.0f;
    vec3 p      = vec3(along, across + off, depth);
    float warp  = fbm(vec3(p.x * 0.35f, p.y * 1.6f, p.z * 1.6f + seed)) - 0.5f;
    float r     = length(vec2(p.y, p.z)) + 0.22f * warp + 0.015f * sinf(p.x * 2.1f + seed * 5.0f);
    float ring  = fract(r * rings);
    float late_ = smoothstep(0.62f, 0.92f, ring) * (1.0f - smoothstep(0.96f, 1.0f, ring));
    float fibre = noise(vec3(along * 3.0f, across * 160.0f, seed * 7.3f));
    float fine  = noise(vec3(along * 1.1f, across * 40.0f, seed * 2.9f + 11.0f));
    float t = late_ * 0.85f * contrast + 0.3f * (fibre - 0.5f) + 0.25f * (fine - 0.5f) + 0.5f * (1.0f - contrast) * 0.3f;
    vec3 c  = mix(early, late, clamp(t, 0.0f, 1.0f));
    figure  = noise(vec3(along * 0.8f, across * 9.0f, seed + 5.0f));
    return c * (0.93f + 0.14f * figure);
}

GLSL Material boardMaterial(vec3 p, vec3 n) {
    Material m;
    m.coat      = F().varnish[0];
    m.coatRough = F().varnish[1];
    m.rough     = 0.55f;
    float figure;
    float ax = fabsf(p.x), az = fabsf(p.z);
    if (n.y > 0.5f && ax < HALF && az < HALF) {
        float file = floorf(p.x + HALF), rank = floorf(HALF - p.z);
        bool dark  = mod(file + rank, 2.0f) < 0.5f;
        float seed = file * 8.0f + rank + 1.0f;
        if (dark)  // walnut
            m.albedo = wood(p.z, p.x, seed, srgb(vec3(98, 66, 44)), srgb(vec3(52, 34, 22)), 6.0f, 0.75f, figure);
        else  // maple
            m.albedo = wood(p.z, p.x, seed, srgb(vec3(226, 196, 148)), srgb(vec3(206, 170, 118)), 4.5f, 0.45f, figure);
        vec2 f      = abs(vec2(fract(p.x + HALF), fract(p.z + HALF)) - 0.5f);
        float joint = smoothstep(0.4985f, 0.4995f, fmaxf(f.x, f.y));
        m.albedo *= 1.0f - 0.45f * joint;
        return m;
    }
    float edge = fmaxf(ax, az);
    if (n.y > 0.5f && edge < HALF + STRING) {
        m.albedo = srgb(vec3(226, 200, 150));  // boxwood stringing
        return m;
    }
    bool sideX   = (n.y > 0.5f) ? az > ax : fabsf(n.z) > 0.5f;
    float along  = sideX ? p.x : p.z;
    float across = sideX ? p.z : p.x;
    if (n.y < 0.5f) across = p.y * 1.0f + (sideX ? p.z : p.x);
    float seed = sideX ? (p.z > 0.0f ? 101.0f : 102.0f) : (p.x > 0.0f ? 103.0f : 104.0f);
    m.albedo   = wood(along, across, seed, srgb(vec3(84, 52, 32)), srgb(vec3(44, 26, 15)), 8.0f, 0.9f, figure);
    return m;
}

GLSL Material pieceMaterial(vec3 local, bool black) {
    Material m;
    float figure;
    float a = atan2f(local.z, local.x);
    if (black) {  // ebony, polished
        m.albedo = wood(local.y * 0.7f, a * 0.35f, 7.0f, srgb(vec3(28, 22, 20)), srgb(vec3(16, 12, 11)), 11.0f, 0.6f,
                        figure);
        m.rough     = 0.3f;
        m.coat      = 1.0f;
        m.coatRough = 0.05f;
    } else {  // boxwood, satin
        m.albedo = wood(local.y * 0.7f, a * 0.35f, 3.0f, srgb(vec3(248, 236, 212)), srgb(vec3(240, 224, 192)), 5.0f,
                        0.2f, figure);
        m.rough     = 0.4f;
        m.coat      = 0.9f;
        m.coatRough = 0.08f;
    }
    if (local.y < 0.004f) {  // the baize under it
        m.albedo = srgb(vec3(20, 60, 32));
        m.rough  = 1.0f;
        m.coat   = 0.0f;
    }
    return m;
}

GLSL Material roomMaterial(vec3 p, vec3 n, vec3& glow) {
    Material m;
    float ceiling = clamp(-n.y, 0.0f, 1.0f);
    ceiling *= ceiling;
    float backdrop = fmaxf(1.0f - fabsf(n.y), n.y >= 0.0f ? smoothstep(7.0f, 20.0f, length(vec2(p.x, p.z))) : 0.0f);
    glow           = load3(F().sky) * ceiling + load3(F().backdrop) * backdrop;
    float weave    = noise(p * 60.0f) * 0.5f + noise(p * 8.0f + 3.0f) * 0.5f;
    m.albedo       = vec3(F().floor[0], F().floor[1], F().floor[2]) * (1.0f + F().floor[3] * (weave - 0.5f)) *
               (1.0f - ceiling);
    float floor_ = smoothstep(0.97f, 1.0f, n.y);
    m.rough      = mix(1.0f, F().floor_surface[0], floor_);
    m.coat       = F().floor_surface[1] * floor_;
    m.coatRough  = F().floor_surface[2];
    return m;
}

GLSL vec3 ambient(vec3) { return load3(F().sky) * 0.5f; }

// ---------------------------------------------------------------------------------------------------------------
// BSDF: a clear coat over a dielectric base (diffuse plus GGX specular)

GLSL float fresnel(float c) { return 0.04f + 0.96f * powf(1.0f - c, 5.0f); }
GLSL float ggx(float NoH, float a2) {
    float d = NoH * NoH * (a2 - 1.0f) + 1.0f;
    return a2 / (PI * d * d);
}
GLSL float smith1(float NoX, float a2) { return 2.0f * NoX / (NoX + sqrtf(a2 + (1.0f - a2) * NoX * NoX)); }
GLSL float alpha2(float rough) { return fmaxf(rough * rough * rough * rough, 1e-7f); }

GLSL void lobes(const Material& m, float NoV, float& pd, float& ps, float& pc) {
    float fc  = m.coat * fresnel(NoV);
    float fs  = fresnel(NoV) * (1.0f - fc);
    float lum = dot(m.albedo, vec3(0.2126f, 0.7152f, 0.0722f));
    float fd  = lum * (1.0f - fresnel(NoV)) * (1.0f - fc);
    float sum = fc + fs + fd + 1e-6f;
    pd = fd / sum, ps = fs / sum, pc = fc / sum;
}

GLSL vec3 evalBsdf(const Material& m, vec3 n, vec3 v, vec3 l, float& pdf) {
    pdf       = 0.0f;
    float NoL = dot(n, l), NoV = fmaxf(dot(n, v), 1e-4f);
    if (NoL <= 0.0f) return vec3(0.0f);
    vec3 h    = normalize(v + l);
    float NoH = fmaxf(dot(n, h), 0.0f), VoH = fmaxf(dot(v, h), 0.0f);
    float ab = alpha2(m.rough), ac = alpha2(m.coatRough);
    float Fr = fresnel(VoH);
    float Db = ggx(NoH, ab), Dc = ggx(NoH, ac);
    float specB       = Db * smith1(NoV, ab) * smith1(NoL, ab) * Fr / (4.0f * NoV * NoL);
    float specC       = m.coat * Dc * smith1(NoV, ac) * smith1(NoL, ac) * Fr / (4.0f * NoV * NoL);
    float attenuation = (1.0f - m.coat * fresnel(NoV)) * (1.0f - m.coat * fresnel(NoL));
    vec3 diffuse      = m.albedo / PI * (1.0f - fresnel(NoL)) * (1.0f - fresnel(NoV)) * 1.05f;
    vec3 f            = vec3(specC) + attenuation * (diffuse + vec3(specB));
    float pd, ps, pc;
    lobes(m, NoV, pd, ps, pc);
    pdf = pd * NoL / PI + ps * Db * smith1(NoV, ab) / (4.0f * NoV) + pc * Dc * smith1(NoV, ac) / (4.0f * NoV);
    return f * NoL;
}

GLSL void basis(vec3 n, vec3& t, vec3& b) {
    float s = n.z >= 0.0f ? 1.0f : -1.0f;
    float a = -1.0f / (s + n.z);
    float c = n.x * n.y * a;
    t       = vec3(1.0f + s * n.x * n.x * a, s * c, -s * n.x);
    b       = vec3(c, s + n.y * n.y * a, -n.y);
}

GLSL vec3 sampleVndf(vec3 v, float alpha, float u1, float u2) {
    vec3 vh    = normalize(vec3(alpha * v.x, alpha * v.y, v.z));
    float len2 = vh.x * vh.x + vh.y * vh.y;
    vec3 t1    = len2 > 0.0f ? vec3(-vh.y, vh.x, 0.0f) * rsqrtf(len2) : vec3(1, 0, 0);
    vec3 t2    = cross(vh, t1);
    float r = sqrtf(u1), phi = 2.0f * PI * u2;
    float p1 = r * cosf(phi), p2 = r * sinf(phi);
    float s = 0.5f * (1.0f + vh.z);
    p2      = (1.0f - s) * sqrtf(fmaxf(0.0f, 1.0f - p1 * p1)) + s * p2;
    vec3 nh = p1 * t1 + p2 * t2 + sqrtf(fmaxf(0.0f, 1.0f - p1 * p1 - p2 * p2)) * vh;
    return normalize(vec3(alpha * nh.x, alpha * nh.y, fmaxf(1e-6f, nh.z)));
}

GLSL vec3 sampleBsdf(const Material& m, vec3 n, vec3 v, vec3 u, vec3& l, float& pdf) {
    vec3 t, b;
    basis(n, t, b);
    vec3 vt   = vec3(dot(v, t), dot(v, b), dot(v, n));
    float NoV = fmaxf(vt.z, 1e-4f);
    float pd, ps, pc;
    lobes(m, NoV, pd, ps, pc);
    float pick = u.x, u1 = u.y, u2 = u.z;
    if (pick < pd) {
        float r = sqrtf(u1), phi = 2.0f * PI * u2;
        vec3 lt = vec3(r * cosf(phi), r * sinf(phi), sqrtf(fmaxf(0.0f, 1.0f - u1)));
        l       = lt.x * t + lt.y * b + lt.z * n;
    } else {
        float rough = pick < pd + ps ? m.rough : m.coatRough;
        vec3 h      = sampleVndf(vt, rough * rough, u1, u2);
        vec3 lt     = reflect(-vt, h);
        l           = lt.x * t + lt.y * b + lt.z * n;
    }
    return evalBsdf(m, n, v, l, pdf);
}

// ---------------------------------------------------------------------------------------------------------------
// Lights

GLSL int pickLight(float u) {
    for (int i = 0; i < F().light_count - 1; ++i)
        if (u < F().light_cdf[i]) return i;
    return F().light_count - 1;
}
GLSL float lightProbability(int i) { return F().light_cdf[i] - (i > 0 ? F().light_cdf[i - 1] : 0.0f); }

// A rectangular light seen from o as a spherical rectangle (Urena, Fajardo and King, 2013).
struct SphQuad {
    vec3 x, y, z;
    float x0, x1, y0, y1, z0, b0, b1, k, S;
};

GLSL SphQuad sphQuad(int i, vec3 o) {
    SphQuad q;
    float w = length(lightU(i)), h = length(lightV(i));
    q.x    = lightU(i) / w;
    q.y    = lightV(i) / h;
    q.z    = cross(q.x, q.y);
    vec3 d = lightC(i) - 0.5f * (lightU(i) + lightV(i)) - o;  // to a corner
    q.z0   = dot(d, q.z);
    if (q.z0 > 0.0f) q.z = -q.z, q.z0 = -q.z0;
    q.x0 = dot(d, q.x), q.y0 = dot(d, q.y);
    q.x1 = q.x0 + w, q.y1 = q.y0 + h;
    vec3 n0  = normalize(cross(vec3(q.x0, q.y0, q.z0), vec3(q.x1, q.y0, q.z0)));
    vec3 n1  = normalize(cross(vec3(q.x1, q.y0, q.z0), vec3(q.x1, q.y1, q.z0)));
    vec3 n2  = normalize(cross(vec3(q.x1, q.y1, q.z0), vec3(q.x0, q.y1, q.z0)));
    vec3 n3  = normalize(cross(vec3(q.x0, q.y1, q.z0), vec3(q.x0, q.y0, q.z0)));
    float g0 = acosf(clamp(-dot(n0, n1), -1.0f, 1.0f)), g1 = acosf(clamp(-dot(n1, n2), -1.0f, 1.0f));
    float g2 = acosf(clamp(-dot(n2, n3), -1.0f, 1.0f)), g3 = acosf(clamp(-dot(n3, n0), -1.0f, 1.0f));
    q.b0 = n0.z, q.b1 = n2.z;
    q.k  = 2.0f * PI - g2 - g3;
    q.S  = g0 + g1 - q.k;
    return q;
}

GLSL bool spherical(const SphQuad& q) { return q.S > 1e-3f && q.S < 6.0f; }

GLSL vec3 sphQuadSample(const SphQuad& q, float u, float v) {
    float au = u * q.S + q.k;
    float fu = (cosf(au) * q.b0 - q.b1) / sinf(au);
    float cu = clamp((fu > 0.0f ? 1.0f : -1.0f) / sqrtf(fu * fu + q.b0 * q.b0), -1.0f, 1.0f);
    float xu = clamp(-(cu * q.z0) / sqrtf(fmaxf(1.0f - cu * cu, 1e-12f)), q.x0, q.x1);
    float d  = sqrtf(xu * xu + q.z0 * q.z0);
    float h0 = q.y0 / sqrtf(d * d + q.y0 * q.y0), h1 = q.y1 / sqrtf(d * d + q.y1 * q.y1);
    float hv = mix(h0, h1, v);
    float yv = hv * hv < 1.0f - 1e-6f ? hv * d / sqrtf(1.0f - hv * hv) : q.y1;
    return xu * q.x + yv * q.y + q.z0 * q.z;
}

GLSL float lightPdf(int i, vec3 o, vec3 rd, float t) {
    SphQuad q = sphQuad(i, o);
    if (spherical(q)) return lightProbability(i) / q.S;
    vec3 n     = normalize(cross(lightU(i), lightV(i)));
    float cosL = fabsf(dot(rd, n));
    float area = length(lightU(i)) * length(lightV(i));
    return lightProbability(i) * t * t / fmaxf(cosL * area, 1e-8f);
}

GLSL vec3 lightRadiance(int i, vec3 rd) {
    vec3 n = normalize(cross(lightU(i), lightV(i)));
    return dot(rd, n) < 0.0f ? lightL(i) : vec3(0.0f);
}

// ---------------------------------------------------------------------------------------------------------------

GLSL vec3 trace(vec3 ro, vec3 rd, Path& path) {
    vec3 radiance   = vec3(0.0f);
    vec3 throughput = vec3(1.0f);
    float lastPdf   = 0.0f;
    bool seeLights  = false;
    for (int bounce = 0; bounce <= F().bounces; ++bounce) {
        vec4 forLight = sample4(1 + 2 * bounce, path), forBsdf = sample4(2 + 2 * bounce, path);
        Hit h;
        if (!intersect(ro, rd, seeLights, h)) {
            radiance += throughput * ambient(rd);
            if (bounce == 0) path.normal = -rd;
            break;
        }
        if (h.mat == MAT_LIGHT) {  // never on the first hit
            vec3 le  = lightRadiance(h.id, rd);
            float pl = lightPdf(h.id, ro, rd, h.t);
            float w  = lastPdf * lastPdf / (lastPdf * lastPdf + pl * pl);
            radiance += throughput * le * w;
            break;
        }

        vec3 p = ro + rd * h.t;
        vec3 v = -rd;
        if (dot(h.ng, v) < 0.0f) h.ng = -h.ng, h.n = -h.n;
        if (dot(h.n, v) < 0.0f) h.n = normalize(h.n + h.ng * (0.01f - dot(h.n, v)));

        Material m;
        if (h.mat == MAT_ROOM) {
            vec3 glow;
            m = roomMaterial(p, h.n, glow);
            radiance += throughput * glow;
        } else if (h.mat == MAT_BOARD)
            m = boardMaterial(p, h.ng);
        else
            m = pieceMaterial(h.local, params.pieces[h.id].black != 0);
        if (bounce == 0) {
            path.albedo = max(m.albedo, vec3(0.08f));
            path.normal = h.n;
            path.depth  = h.t;
        }

        vec3 origin = p + h.ng * EPS;

        bool room = h.mat == MAT_ROOM;
        if (F().light_count > 0) {
            int i = pickLight(forLight.z);
            vec3 wi, le;
            float d, pl;
            const float sun = F().light_sun[i];
            if (sun > 0.0f) {
                float c = mix(1.0f, sun, forLight.x), s = sqrtf(fmaxf(0.0f, 1.0f - c * c));
                float phi = 2.0f * PI * forLight.y;
                vec3 t, b;
                basis(lightC(i), t, b);
                wi = normalize(c * lightC(i) + s * cosf(phi) * t + s * sinf(phi) * b);
                d  = 1e4f;
                le = lightL(i);
                pl = lightProbability(i) / (2.0f * PI * (1.0f - sun));
            } else {
                SphQuad sq = sphQuad(i, origin);
                float u = forLight.x, vv = forLight.y;
                wi = spherical(sq) ? sphQuadSample(sq, u, vv)
                                   : lightC(i) + (u - 0.5f) * lightU(i) + (vv - 0.5f) * lightV(i) - origin;
                d  = length(wi);
                wi /= d;
                le = lightRadiance(i, wi);
                pl = spherical(sq) ? lightProbability(i) / sq.S : lightPdf(i, origin, wi, d);
            }
            if (dot(wi, h.ng) > 0.0f && dot(le, le) > 0.0f && !occluded(origin, wi, d * 0.999f)) {
                Material lit = m;
                if (room) lit.coat = 0.0f;
                float pdfB;
                vec3 f  = evalBsdf(lit, h.n, v, wi, pdfB);
                float w = (room || sun > 0.0f) ? 1.0f : pl * pl / (pl * pl + pdfB * pdfB);
                vec3 c  = throughput * f * le * w / pl;
                if (bounce > 0) c = min(c, vec3(8.0f));
                radiance += c;
            }
        }

        vec3 wi;
        float pdf;
        vec3 f = sampleBsdf(m, h.n, v, vec3(forBsdf.z, forBsdf.x, forBsdf.y), wi, pdf);
        if (pdf <= 1e-8f || dot(wi, h.ng) <= 0.0f) break;
        throughput *= f / pdf;
        lastPdf   = pdf;
        seeLights = !room;

        if (bounce >= 2) {
            float survive = clamp(fmaxf(throughput.x, fmaxf(throughput.y, throughput.z)), 0.05f, 0.95f);
            if (forLight.w > survive) break;
            throughput /= survive;
        }
        ro = origin;
        rd = wi;
    }
    return radiance;
}

extern "C" __global__ void __raygen__trace() {
    const uint3 index = optixGetLaunchIndex();
    const int x = int(index.x), y = int(index.y);
    const int width = params.width, height = params.height;
    const vec3 camPos = load3(F().cam_pos), camRight = load3(F().cam_right), camUp = load3(F().cam_up);
    const vec3 camForward = load3(F().cam_forward);
    const float aspect    = float(width) / float(height);

    vec4 radiance = vec4(0.0f), guide = vec4(0.0f), geometry = vec4(0.0f);
    const unsigned pixelSeed = pcg(unsigned(x) + pcg(unsigned(y) + pcg(unsigned(F().seed) + 0x51ed27u)));
    for (int k = 0; k < params.samples; ++k) {
        Path path;
        path.pixelSeed = pixelSeed;
        path.sample    = params.first_sample + k;
        path.albedo    = vec3(1.0f);
        path.normal    = vec3(0.0f, 1.0f, 0.0f);
        path.depth     = 1000.0f;

        // A random point of the pixel, through a thin lens focused at the target.
        vec4 forCamera = sample4(0, path);
        vec2 ndc       = vec2((float(x) + forCamera.x) / float(width), (float(y) + forCamera.y) / float(height)) *
                       2.0f - 1.0f;
        vec3 dir = normalize(camForward + camRight * ndc.x * F().tan_half_fov * aspect +
                             camUp * ndc.y * F().tan_half_fov);
        vec3 origin = camPos;
        if (F().aperture > 0.0f) {
            vec3 focus = camPos + dir * (F().focus_dist / dot(dir, camForward));
            float r = sqrtf(forCamera.z) * F().aperture, phi = 2.0f * PI * forCamera.w;
            origin += camRight * r * cosf(phi) + camUp * r * sinf(phi);
            dir = normalize(focus - origin);
        }

        vec3 c = trace(origin, dir, path);
        if (isnan(c.x) || isnan(c.y) || isnan(c.z) || isinf(c.x) || isinf(c.y) || isinf(c.z)) c = vec3(0.0f);
        radiance += vec4(c, 1.0f);
        float l   = dot(c, vec3(0.2126f, 0.7152f, 0.0722f));
        bool keep = path.sample < GUIDE_SAMPLES;
        guide += vec4(keep ? path.albedo : vec3(0.0f), l * l);
        geometry += keep ? vec4(path.normal, path.depth) : vec4(0.0f);
    }

    const int i = y * width + x;
    float4 r = params.radiance[i], g = params.guide[i], e = params.geometry[i];
    params.radiance[i] = make_float4(r.x + radiance.x, r.y + radiance.y, r.z + radiance.z, r.w + radiance.w);
    params.guide[i]    = make_float4(g.x + guide.x, g.y + guide.y, g.z + guide.z, g.w + guide.w);
    params.geometry[i] = make_float4(e.x + geometry.x, e.y + geometry.y, e.z + geometry.z, e.w + geometry.w);
}

// The piece hit: its distance, triangle, instance (= its index in params.pieces) and barycentrics.
extern "C" __global__ void __closesthit__piece() {
    optixSetPayload_0(__float_as_uint(optixGetRayTmax()));
    optixSetPayload_1(optixGetPrimitiveIndex());
    optixSetPayload_2(optixGetInstanceId());
    const float2 b = optixGetTriangleBarycentrics();
    optixSetPayload_3(__float_as_uint(b.x));
    optixSetPayload_4(__float_as_uint(b.y));
}

extern "C" __global__ void __miss__none() { optixSetPayload_2(NO_PIECE); }
