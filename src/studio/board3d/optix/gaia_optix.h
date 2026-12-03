/* The 3D board's OptiX tracer, as Rust sees it (optix/mod.rs mirrors these types).
 *
 * The tracer fills the same three accumulation images as the OpenGL one (trace.frag):
 * radiance and sample count, the first hit's albedo and the luminance squared, the first
 * hit's normal and distance. The rest of the chain (the filter, the display, the
 * overlay, the ghost) stays OpenGL's. When the OpenGL context runs on the same NVIDIA
 * device, the images go straight to its textures (CUDA-OpenGL interop); otherwise they
 * come back through host memory.
 *
 * Every call returns 0 on success; otherwise gaia_optix_error() tells what failed. */

#ifndef GAIA_OPTIX_H
#define GAIA_OPTIX_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GAIA_MAX_LIGHTS 4
#define GAIA_MAX_PIECES 40
#define GAIA_MESHES 6

/* What changes from one image to the next: the camera, the light, the board's finish. */
typedef struct GaiaFrame {
    float cam_pos[3], cam_right[3], cam_up[3], cam_forward[3];
    float tan_half_fov, aperture, focus_dist;
    int bounces, seed;
    int light_count;
    float light_c[GAIA_MAX_LIGHTS][3], light_u[GAIA_MAX_LIGHTS][3];
    float light_v[GAIA_MAX_LIGHTS][3], light_l[GAIA_MAX_LIGHTS][3];
    float light_cdf[GAIA_MAX_LIGHTS], light_sun[GAIA_MAX_LIGHTS];
    float sky[3], backdrop[3];
    float floor[4], floor_surface[3], varnish[2];
} GaiaFrame;

/* A piece on the board: where its base stands, its turn round y, its mesh. */
typedef struct GaiaPiece {
    float x, z, cos, sin;
    int kind, black;
} GaiaPiece;

/* One of the six meshes, in the piece's own space. */
typedef struct GaiaMesh {
    const float* positions; /* x, y, z per vertex */
    const float* normals;   /* x, y, z per vertex */
    const unsigned* indices;
    unsigned vertex_count, triangle_count;
} GaiaMesh;

/* The images, in the order of the OpenGL textures handed to gaia_optix_resize(). */
enum { GAIA_RADIANCE = 0, GAIA_GUIDE = 1, GAIA_GEOMETRY = 2, GAIA_DENOISED = 3, GAIA_IMAGES = 4 };

typedef struct GaiaOptix GaiaOptix;

/* NULL when OptiX cannot run here (no NVIDIA driver, no OptiX in it, ...), the reason in
 * `error`. With `gl_interop`, the OpenGL context must be current: the device chosen is
 * the one it runs on, if it runs on an NVIDIA one. `trace` is trace.cu as OptiX-IR, `kernels_ptx`
 * kernels.cu as PTX. */
GaiaOptix* gaia_optix_create(const char* trace, size_t trace_len, const char* kernels_ptx,
                             size_t kernels_len, int gl_interop, char* error, size_t error_len);
void gaia_optix_destroy(GaiaOptix* o);
const char* gaia_optix_error(const GaiaOptix* o);

/* The device's name, whether the images go straight to OpenGL, its memory. */
int gaia_optix_info(GaiaOptix* o, char* name, size_t name_len, int* interop, size_t* free_bytes,
                    size_t* total_bytes);

int gaia_optix_set_meshes(GaiaOptix* o, const GaiaMesh* meshes, int count);
int gaia_optix_set_pieces(GaiaOptix* o, const GaiaPiece* pieces, int count);

/* The images' size, and the OpenGL textures they go to (RGBA32F, RGBA32F, RGBA32F,
 * RGBA16F; ignored without interop). Clears the accumulation. Memory is allocated only
 * when the image grows: the preview and the image at rest take turns for free. With
 * `denoiser`, the denoiser too, unless it would leave less than GAIA_OPTIX_RESERVE_MB
 * (512 by default) free: gaia_optix_has_denoiser() then says no, and gaia_optix_error()
 * why. */
int gaia_optix_resize(GaiaOptix* o, int width, int height, const unsigned textures[GAIA_IMAGES],
                      int denoiser);
int gaia_optix_has_denoiser(const GaiaOptix* o);
int gaia_optix_clear(GaiaOptix* o);

/* `samples` more samples of every pixel, numbered from `first_sample`. Asynchronous. */
int gaia_optix_trace(GaiaOptix* o, const GaiaFrame* frame, int first_sample, int samples);

/* GPU time of one sample over the image, from the last launch timed that has finished; a
 * negative number while none has. */
float gaia_optix_sample_ms(GaiaOptix* o);

/* With interop: the accumulation into the OpenGL textures (after a trace), or the OpenGL
 * textures into the accumulation (to denoise what OpenGL traced). */
int gaia_optix_publish(GaiaOptix* o);
int gaia_optix_fetch(GaiaOptix* o);

/* Without interop: an image to or from host memory, 4 floats a pixel, rows bottom up. */
int gaia_optix_download(GaiaOptix* o, int image, float* out);
int gaia_optix_upload(GaiaOptix* o, int image, const float* in);

/* The AI denoiser on the accumulation: its result, divided by the albedo as display.frag
 * multiplies it back, goes to the denoised texture (interop) or waits for a download. */
int gaia_optix_denoise(GaiaOptix* o);

#ifdef __cplusplus
}
#endif

#endif
