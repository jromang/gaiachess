// Plain CUDA kernels around the OptiX denoiser: its inputs made from the accumulation, its output made into what
// display.frag reads in place of the a-trous filter's.

#include <cuda_fp16.h>

// The mean radiance, the first hits' mean albedo and normal (over the samples the guides were made of, the first 64).
extern "C" __global__ void prepare_denoiser(const float4* radiance, const float4* guide, const float4* geometry,
                                            float4* color, float4* albedo, float4* normal, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float4 r = radiance[i], g = guide[i], e = geometry[i];
    const float n  = fmaxf(r.w, 1.0f);
    const float gn = fminf(n, 64.0f);
    color[i]       = make_float4(r.x / n, r.y / n, r.z / n, 1.0f);
    albedo[i] = make_float4(fminf(g.x / gn, 1.0f), fminf(g.y / gn, 1.0f), fminf(g.z / gn, 1.0f), 1.0f);
    float3 m  = make_float3(e.x / gn, e.y / gn, e.z / gn);
    float len = sqrtf(m.x * m.x + m.y * m.y + m.z * m.z);
    normal[i] = len > 1e-4f ? make_float4(m.x / len, m.y / len, m.z / len, 0.0f) : make_float4(0.0f, 1.0f, 0.0f, 0.0f);
}

// The denoised radiance divided by the albedo display.frag multiplies it back by (its clamp included): the light, as
// the a-trous filter leaves it. As halfs for the RGBA16F texture, or as floats for host memory (`floats` may be
// `denoised` itself: each thread reads its pixel before writing it).
extern "C" __global__ void finish_denoiser(const float4* denoised, const float4* radiance, const float4* guide,
                                           ushort4* halves, float4* floats, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float4 d = denoised[i], r = radiance[i], g = guide[i];
    const float gn = fminf(fmaxf(r.w, 1.0f), 64.0f);
    const float ax = fmaxf(g.x / gn, 0.02f), ay = fmaxf(g.y / gn, 0.02f), az = fmaxf(g.z / gn, 0.02f);
    const float lx = fminf(fmaxf(d.x, 0.0f) / ax, 65000.0f);
    const float ly = fminf(fmaxf(d.y, 0.0f) / ay, 65000.0f);
    const float lz = fminf(fmaxf(d.z, 0.0f) / az, 65000.0f);
    if (halves) {
        halves[i] = make_ushort4(__half_as_ushort(__float2half_rn(lx)), __half_as_ushort(__float2half_rn(ly)),
                                 __half_as_ushort(__float2half_rn(lz)), __half_as_ushort(__float2half_rn(0.0f)));
    }
    if (floats) floats[i] = make_float4(lx, ly, lz, 0.0f);
}
