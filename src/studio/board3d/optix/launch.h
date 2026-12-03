// The launch parameters of trace.cu, written by host.cpp before each launch.

#pragma once

#include <optix_types.h>

#include "gaia_optix.h"

struct Launch {
    // The accumulation, a float4 per pixel, rows bottom up as OpenGL's textures.
    float4* radiance;
    float4* guide;
    float4* geometry;
    int width, height;
    int first_sample, samples;

    GaiaFrame frame;

    // The pieces: an instance each (instanceId = its index here), 0 when there are none.
    OptixTraversableHandle scene;
    int piece_count;
    GaiaPiece pieces[GAIA_MAX_PIECES];
    // Each mesh's vertices, corner normals and triangles, for shading a hit.
    const float* positions[GAIA_MESHES];
    const float* normals[GAIA_MESHES];
    const unsigned* indices[GAIA_MESHES];
};
