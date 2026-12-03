// The few GLSL types and functions trace.frag uses, for CUDA: its port in trace.cu then reads line for line as the
// shader does, which is what keeps the two tracers drawing the same picture.

#pragma once

#define GLSL __device__ __forceinline__

struct vec2 {
    float x, y;
    vec2() = default;
    GLSL constexpr explicit vec2(float s) : x(s), y(s) {}
    GLSL constexpr vec2(float a, float b) : x(a), y(b) {}
};

struct vec3 {
    float x, y, z;
    vec3() = default;
    GLSL constexpr explicit vec3(float s) : x(s), y(s), z(s) {}
    GLSL constexpr vec3(float a, float b, float c) : x(a), y(b), z(c) {}
};

struct vec4 {
    float x, y, z, w;
    vec4() = default;
    GLSL constexpr explicit vec4(float s) : x(s), y(s), z(s), w(s) {}
    GLSL constexpr vec4(float a, float b, float c, float d) : x(a), y(b), z(c), w(d) {}
    GLSL constexpr vec4(vec3 v, float d) : x(v.x), y(v.y), z(v.z), w(d) {}
};

// Arithmetic, component by component, and with a scalar on either side.
#define GLSL_OPS(V, APPLY)                                                                  \
    GLSL V operator+(V a, V b) { return APPLY(a, b, +); }                                   \
    GLSL V operator-(V a, V b) { return APPLY(a, b, -); }                                   \
    GLSL V operator*(V a, V b) { return APPLY(a, b, *); }                                   \
    GLSL V operator/(V a, V b) { return APPLY(a, b, /); }                                   \
    GLSL V operator+(V a, float s) { return a + V(s); }                                     \
    GLSL V operator-(V a, float s) { return a - V(s); }                                     \
    GLSL V operator*(V a, float s) { return a * V(s); }                                     \
    GLSL V operator/(V a, float s) { return a / V(s); }                                     \
    GLSL V operator+(float s, V a) { return V(s) + a; }                                     \
    GLSL V operator-(float s, V a) { return V(s) - a; }                                     \
    GLSL V operator*(float s, V a) { return V(s) * a; }                                     \
    GLSL V operator/(float s, V a) { return V(s) / a; }                                     \
    GLSL V operator-(V a) { return V(0.0f) - a; }                                           \
    GLSL V& operator+=(V& a, V b) { return a = a + b; }                                     \
    GLSL V& operator-=(V& a, V b) { return a = a - b; }                                     \
    GLSL V& operator*=(V& a, V b) { return a = a * b; }                                     \
    GLSL V& operator/=(V& a, V b) { return a = a / b; }                                     \
    GLSL V& operator*=(V& a, float s) { return a = a * s; }                                 \
    GLSL V& operator/=(V& a, float s) { return a = a / s; }

#define GLSL_APPLY2(a, b, op) vec2(a.x op b.x, a.y op b.y)
#define GLSL_APPLY3(a, b, op) vec3(a.x op b.x, a.y op b.y, a.z op b.z)
#define GLSL_APPLY4(a, b, op) vec4(a.x op b.x, a.y op b.y, a.z op b.z, a.w op b.w)
GLSL_OPS(vec2, GLSL_APPLY2)
GLSL_OPS(vec3, GLSL_APPLY3)
GLSL_OPS(vec4, GLSL_APPLY4)

GLSL float dot(vec2 a, vec2 b) { return a.x * b.x + a.y * b.y; }
GLSL float dot(vec3 a, vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
GLSL vec3 cross(vec3 a, vec3 b) { return vec3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
GLSL float length(vec2 v) { return sqrtf(dot(v, v)); }
GLSL float length(vec3 v) { return sqrtf(dot(v, v)); }
GLSL vec2 normalize(vec2 v) { return v * rsqrtf(dot(v, v)); }
GLSL vec3 normalize(vec3 v) { return v * rsqrtf(dot(v, v)); }
GLSL vec3 reflect(vec3 i, vec3 n) { return i - 2.0f * dot(n, i) * n; }

GLSL float clamp(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }
GLSL vec3 clamp(vec3 v, float lo, float hi) { return vec3(clamp(v.x, lo, hi), clamp(v.y, lo, hi), clamp(v.z, lo, hi)); }
GLSL vec2 max(vec2 v, float s) { return vec2(fmaxf(v.x, s), fmaxf(v.y, s)); }
GLSL vec3 max(vec3 v, float s) { return vec3(fmaxf(v.x, s), fmaxf(v.y, s), fmaxf(v.z, s)); }
GLSL vec3 max(vec3 a, vec3 b) { return vec3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)); }
GLSL vec3 min(vec3 v, float s) { return vec3(fminf(v.x, s), fminf(v.y, s), fminf(v.z, s)); }
GLSL vec3 min(vec3 a, vec3 b) { return vec3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)); }
GLSL vec2 abs(vec2 v) { return vec2(fabsf(v.x), fabsf(v.y)); }
GLSL vec3 floor(vec3 v) { return vec3(floorf(v.x), floorf(v.y), floorf(v.z)); }
GLSL float fract(float x) { return x - floorf(x); }
GLSL vec3 fract(vec3 v) { return v - floor(v); }
GLSL float mod(float x, float y) { return x - y * floorf(x / y); }
GLSL float sign(float x) { return x > 0.0f ? 1.0f : x < 0.0f ? -1.0f : 0.0f; }
GLSL float mix(float a, float b, float t) { return a + (b - a) * t; }
GLSL vec3 mix(vec3 a, vec3 b, float t) { return a + (b - a) * t; }
GLSL float smoothstep(float e0, float e1, float x) {
    float t = clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
GLSL vec3 pow(vec3 v, vec3 e) { return vec3(powf(v.x, e.x), powf(v.y, e.y), powf(v.z, e.z)); }
GLSL vec3 load3(const float* p) { return vec3(p[0], p[1], p[2]); }
GLSL float3 f3(vec3 v) { return make_float3(v.x, v.y, v.z); }
