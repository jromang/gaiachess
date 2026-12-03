// The host side of the 3D board's OptiX tracer (gaia_optix.h): CUDA and OptiX loaded from the driver at run time, so
// that the program starts and falls back to OpenGL on a machine without them; the pipeline of trace.cu; an
// acceleration structure per piece mesh and one of instances for the pieces on the board; the accumulation images,
// shared with OpenGL's textures when both run on the same device; the AI denoiser.

#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>

#include <cuda.h>
#include <vector_types.h>

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "gaia_optix.h"
#include "launch.h"

// The layouts optix/mod.rs mirrors.
static_assert(sizeof(GaiaFrame) == 356, "GaiaFrame as Rust declares it");
static_assert(sizeof(GaiaPiece) == 24, "GaiaPiece as Rust declares it");
static_assert(sizeof(GaiaMesh) == 32, "GaiaMesh as Rust declares it");

namespace {

// ---------------------------------------------------------------------------------------------------------------
// The CUDA driver, found at run time: the program does not link against it.

#define CUDA_FUNCTIONS(X)                                                                                         \
    X(cuInit)                                                                                                     \
    X(cuDeviceGetCount)                                                                                           \
    X(cuDeviceGet)                                                                                                \
    X(cuDeviceGetName)                                                                                            \
    X(cuDevicePrimaryCtxRetain)                                                                                   \
    X(cuDevicePrimaryCtxRelease)                                                                                  \
    X(cuCtxPushCurrent)                                                                                           \
    X(cuCtxPopCurrent)                                                                                            \
    X(cuStreamCreate)                                                                                             \
    X(cuStreamDestroy)                                                                                            \
    X(cuStreamSynchronize)                                                                                        \
    X(cuMemAlloc)                                                                                                 \
    X(cuMemFree)                                                                                                  \
    X(cuMemcpyHtoDAsync)                                                                                          \
    X(cuMemcpyDtoHAsync)                                                                                          \
    X(cuMemsetD32Async)                                                                                           \
    X(cuMemcpy2DAsync)                                                                                            \
    X(cuMemGetInfo)                                                                                               \
    X(cuEventCreate)                                                                                              \
    X(cuEventDestroy)                                                                                             \
    X(cuEventRecord)                                                                                              \
    X(cuEventQuery)                                                                                               \
    X(cuEventElapsedTime)                                                                                         \
    X(cuModuleLoadData)                                                                                           \
    X(cuModuleUnload)                                                                                             \
    X(cuModuleGetFunction)                                                                                        \
    X(cuLaunchKernel)                                                                                             \
    X(cuGetErrorString)                                                                                           \
    X(cuGraphicsUnregisterResource)                                                                               \
    X(cuGraphicsMapResources)                                                                                     \
    X(cuGraphicsUnmapResources)                                                                                   \
    X(cuGraphicsSubResourceGetMappedArray)

// The OpenGL interop entry points, declared here rather than through cudaGL.h, which wants the OpenGL headers.
using GlRegisterImage = CUresult (*)(CUgraphicsResource*, unsigned int image, unsigned int target, unsigned int flags);
using GlGetDevices    = CUresult (*)(unsigned int* count, CUdevice* devices, unsigned int capacity, int list);
constexpr unsigned GL_TEXTURE_2D_ = 0x0DE1;
constexpr int GL_DEVICE_LIST_ALL  = 1;

struct Cuda {
    // f##_ keeps the name as written; decltype(&f) takes the prototype the header maps it to (cuMemAlloc_v2...).
#define DECLARE(f) decltype(&f) f##_ = nullptr;
    CUDA_FUNCTIONS(DECLARE)
#undef DECLARE
    GlRegisterImage cuGraphicsGLRegisterImage_ = nullptr;
    GlGetDevices cuGLGetDevices_               = nullptr;
    bool loaded                                = false;
};

Cuda cu;

// The CUDA version whose entry points are asked for: the oldest driver that may run this.
constexpr int CUDA_ABI = 12000;

bool load_cuda(std::string& error) {
    if (cu.loaded) return true;
#ifdef _WIN32
    void* lib = (void*)LoadLibraryA("nvcuda.dll");
    auto symbol = [&](const char* name) { return (void*)GetProcAddress((HMODULE)lib, name); };
#else
    void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    auto symbol = [&](const char* name) { return dlsym(lib, name); };
#endif
    if (!lib) {
        error = "no NVIDIA driver (libcuda)";
        return false;
    }
    auto get_proc = (decltype(&cuGetProcAddress))symbol("cuGetProcAddress_v2");
    if (!get_proc) {
        error = "the NVIDIA driver is too old (no cuGetProcAddress_v2)";
        return false;
    }
    auto get = [&](const char* name, void** out) {
        CUdriverProcAddressQueryResult status;
        if (get_proc(name, out, CUDA_ABI, CU_GET_PROC_ADDRESS_DEFAULT, &status) != CUDA_SUCCESS || !*out) {
            error = std::string("the NVIDIA driver lacks ") + name;
            return false;
        }
        return true;
    };
#define LOAD(f) \
    if (!get(#f, (void**)&cu.f##_)) return false;
    CUDA_FUNCTIONS(LOAD)
#undef LOAD
    if (!get("cuGraphicsGLRegisterImage", (void**)&cu.cuGraphicsGLRegisterImage_)) return false;
    if (!get("cuGLGetDevices", (void**)&cu.cuGLGetDevices_)) return false;
    cu.loaded = true;
    return true;
}

void log_callback(unsigned int level, const char* tag, const char* message, void*) {
    std::fprintf(stderr, "optix [%u][%s]: %s\n", level, tag, message);
}

// The accumulation images and the denoiser's, a float4 per pixel.
enum { COLOR, ALBEDO, NORMAL, DENOISED, BUFFERS };

}  // namespace

struct GaiaOptix {
    std::string error;
    CUdevice device       = 0;
    CUcontext context     = nullptr;
    CUstream stream       = nullptr;
    bool interop          = false;
    bool debug            = false;  // GAIA_OPTIX_DEBUG: validation, exceptions, unoptimised programs
    char name[256]        = {};
    OptixDeviceContext ox = nullptr;
    OptixModule module    = nullptr;
    OptixProgramGroup groups[3] = {};  // raygen, miss, hit group
    OptixPipeline pipeline      = nullptr;
    CUdeviceptr records         = 0;
    OptixShaderBindingTable sbt = {};
    CUmodule kernels            = nullptr;
    CUfunction prepare = nullptr, finish = nullptr;
    CUdeviceptr launch = 0;
    Launch params      = {};

    // The meshes: vertices, normals, triangles, and an acceleration structure each.
    CUdeviceptr positions[GAIA_MESHES] = {}, normals[GAIA_MESHES] = {}, indices[GAIA_MESHES] = {};
    CUdeviceptr gas[GAIA_MESHES]                 = {};
    OptixTraversableHandle gas_handle[GAIA_MESHES] = {};
    int meshes                                   = 0;

    // The pieces' instances and their hierarchy.
    CUdeviceptr instances = 0, ias = 0, ias_temp = 0;
    size_t ias_size = 0, ias_temp_size = 0;

    // The image's size, and the largest one its memory was made for: the preview while the camera moves (a
    // fraction of the size) and the image back at rest take turns without new allocations.
    int width = 0, height = 0;
    size_t accum_pixels                     = 0;
    CUdeviceptr accum[3]                    = {};
    CUgraphicsResource textures[GAIA_IMAGES] = {};

    // The denoiser, set up for images up to den_width x den_height; skipped when it would leave less than the
    // reserve free (GAIA_OPTIX_RESERVE_MB), the wavelet filter in its place.
    OptixDenoiser denoiser = nullptr;
    CUdeviceptr state = 0, scratch = 0, den[BUFFERS] = {}, halves = 0;
    size_t state_size = 0, scratch_size = 0;
    int den_width = 0, den_height = 0;
    bool denoiser_ready = false;
    size_t reserve      = size_t(512) << 20;

    CUevent started = nullptr, ended = nullptr;
    bool timing         = false;
    int timed_samples   = 0;
    float sample_ms     = -1.0f;
};

namespace {

int fail(GaiaOptix* o, const char* format, ...) {
    char buffer[1024];
    va_list args;
    va_start(args, format);
    std::vsnprintf(buffer, sizeof buffer, format, args);
    va_end(args);
    o->error = buffer;
    return -1;
}

#define CU(call)                                                                       \
    do {                                                                               \
        CUresult r_ = cu.call;                                                         \
        if (r_ != CUDA_SUCCESS) {                                                      \
            const char* s_ = nullptr;                                                  \
            cu.cuGetErrorString_(r_, &s_);                                             \
            return fail(o, "%s: %s (%d)", #call, s_ ? s_ : "unknown error", int(r_)); \
        }                                                                              \
    } while (0)

#define OX(call)                                                                             \
    do {                                                                                     \
        OptixResult r_ = call;                                                               \
        if (r_ != OPTIX_SUCCESS) return fail(o, "%s: %s", #call, optixGetErrorString(r_)); \
    } while (0)

// The context current for the length of a call, as each call may come from another thread than the last.
struct Current {
    explicit Current(GaiaOptix* o) { cu.cuCtxPushCurrent_(o->context); }
    ~Current() {
        CUcontext popped;
        cu.cuCtxPopCurrent_(&popped);
    }
};

void release(CUdeviceptr& p) {
    if (p) cu.cuMemFree_(p);
    p = 0;
}

int realloc_at_least(GaiaOptix* o, CUdeviceptr& p, size_t& capacity, size_t size) {
    if (p && capacity >= size) return 0;
    release(p);
    capacity = 0;
    CU(cuMemAlloc_(&p, size));
    capacity = size;
    return 0;
}

// The device the OpenGL context runs on, when it is a CUDA device; any CUDA device otherwise.
int pick_device(GaiaOptix* o, bool gl_interop) {
    int count = 0;
    CU(cuDeviceGetCount_(&count));
    if (count == 0) return fail(o, "no CUDA device");
    if (gl_interop) {
        unsigned found = 0;
        CUdevice devices[8];
        if (cu.cuGLGetDevices_(&found, devices, 8, GL_DEVICE_LIST_ALL) == CUDA_SUCCESS && found > 0) {
            o->device  = devices[0];
            o->interop = true;
            return 0;
        }
    }
    int wanted = 0;
    if (const char* env = std::getenv("GAIA_OPTIX_DEVICE")) wanted = std::atoi(env);
    CU(cuDeviceGet_(&o->device, wanted < count ? wanted : 0));
    return 0;
}

int make_pipeline(GaiaOptix* o, const std::string& module) {
    OptixModuleCompileOptions mco = {};
    mco.optLevel   = o->debug ? OPTIX_COMPILE_OPTIMIZATION_LEVEL_0 : OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
    mco.debugLevel = o->debug ? OPTIX_COMPILE_DEBUG_LEVEL_FULL : OPTIX_COMPILE_DEBUG_LEVEL_MINIMAL;

    OptixPipelineCompileOptions pco          = {};
    pco.usesMotionBlur                       = 0;
    pco.traversableGraphFlags                = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
    pco.numPayloadValues                     = 5;
    pco.numAttributeValues                   = 2;
    pco.exceptionFlags = o->debug ? OPTIX_EXCEPTION_FLAG_STACK_OVERFLOW | OPTIX_EXCEPTION_FLAG_TRACE_DEPTH
                                  : OPTIX_EXCEPTION_FLAG_NONE;
    pco.pipelineLaunchParamsVariableName     = "params";
    pco.pipelineLaunchParamsSizeInBytes      = sizeof(Launch);
    pco.usesPrimitiveTypeFlags               = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;

    char log[4096];
    size_t log_size = sizeof log;
    OptixResult r = optixModuleCreate(o->ox, &mco, &pco, module.data(), module.size(), log, &log_size, &o->module);
    if (r != OPTIX_SUCCESS) return fail(o, "optixModuleCreate: %s\n%s", optixGetErrorString(r), log);

    OptixProgramGroupDesc desc[3]          = {};
    desc[0].kind                           = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    desc[0].raygen.module                  = o->module;
    desc[0].raygen.entryFunctionName       = "__raygen__trace";
    desc[1].kind                           = OPTIX_PROGRAM_GROUP_KIND_MISS;
    desc[1].miss.module                    = o->module;
    desc[1].miss.entryFunctionName         = "__miss__none";
    desc[2].kind                           = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    desc[2].hitgroup.moduleCH              = o->module;
    desc[2].hitgroup.entryFunctionNameCH   = "__closesthit__piece";
    OptixProgramGroupOptions options       = {};
    log_size                               = sizeof log;
    r = optixProgramGroupCreate(o->ox, desc, 3, &options, log, &log_size, o->groups);
    if (r != OPTIX_SUCCESS) return fail(o, "optixProgramGroupCreate: %s\n%s", optixGetErrorString(r), log);

    OptixPipelineLinkOptions link = {};
    link.maxTraceDepth            = 1;
    log_size                      = sizeof log;
    r = optixPipelineCreate(o->ox, &pco, &link, o->groups, 3, log, &log_size, &o->pipeline);
    if (r != OPTIX_SUCCESS) return fail(o, "optixPipelineCreate: %s\n%s", optixGetErrorString(r), log);
    // One level of tracing (raygen only), instances over geometries.
    OX(optixPipelineSetStackSizeFromCallDepths(o->pipeline, 1, 0, 0, 0, 2));

    // The shader binding table: a header-only record for each program group.
    const size_t record = OPTIX_SBT_RECORD_HEADER_SIZE;
    static_assert(OPTIX_SBT_RECORD_HEADER_SIZE % OPTIX_SBT_RECORD_ALIGNMENT == 0, "records stay aligned");
    alignas(OPTIX_SBT_RECORD_ALIGNMENT) char headers[3][OPTIX_SBT_RECORD_HEADER_SIZE];
    for (int i = 0; i < 3; ++i) OX(optixSbtRecordPackHeader(o->groups[i], headers[i]));
    CU(cuMemAlloc_(&o->records, sizeof headers));
    CU(cuMemcpyHtoDAsync_(o->records, headers, sizeof headers, o->stream));
    CU(cuStreamSynchronize_(o->stream));
    o->sbt.raygenRecord                = o->records;
    o->sbt.missRecordBase              = o->records + record;
    o->sbt.missRecordStrideInBytes     = (unsigned)record;
    o->sbt.missRecordCount             = 1;
    o->sbt.hitgroupRecordBase          = o->records + 2 * record;
    o->sbt.hitgroupRecordStrideInBytes = (unsigned)record;
    o->sbt.hitgroupRecordCount         = 1;
    return 0;
}

int build_accel(GaiaOptix* o, const OptixBuildInput& input, CUdeviceptr& out, size_t& out_size, CUdeviceptr& temp,
                size_t& temp_size, OptixTraversableHandle& handle) {
    OptixAccelBuildOptions options = {};
    options.buildFlags             = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    options.operation              = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes sizes;
    OX(optixAccelComputeMemoryUsage(o->ox, &options, &input, 1, &sizes));
    if (realloc_at_least(o, temp, temp_size, sizes.tempSizeInBytes)) return -1;
    if (realloc_at_least(o, out, out_size, sizes.outputSizeInBytes)) return -1;
    OX(optixAccelBuild(o->ox, o->stream, &options, &input, 1, temp, sizes.tempSizeInBytes, out,
                       sizes.outputSizeInBytes, &handle, nullptr, 0));
    return 0;
}

int upload(GaiaOptix* o, CUdeviceptr& p, const void* data, size_t size) {
    release(p);
    CU(cuMemAlloc_(&p, size));
    CU(cuMemcpyHtoDAsync_(p, data, size, o->stream));
    return 0;
}

void unregister_textures(GaiaOptix* o) {
    for (auto& t : o->textures) {
        if (t) cu.cuGraphicsUnregisterResource_(t);
        t = nullptr;
    }
}

void free_denoiser(GaiaOptix* o) {
    for (auto& d : o->den) release(d);
    release(o->halves);
    release(o->state);
    release(o->scratch);
    o->den_width = o->den_height = 0;
    o->denoiser_ready            = false;
}

void free_images(GaiaOptix* o) {
    unregister_textures(o);
    for (auto& a : o->accum) release(a);
    o->accum_pixels = 0;
    free_denoiser(o);
}

// Whether `bytes` more leave the reserve free on the card; why not in o->error.
bool fits(GaiaOptix* o, size_t bytes) {
    size_t free_bytes = 0, total = 0;
    if (cu.cuMemGetInfo_(&free_bytes, &total) != CUDA_SUCCESS) return false;
    if (free_bytes >= bytes + o->reserve) return true;
    fail(o, "%zu MB needed, %zu MB free, %zu MB kept free (GAIA_OPTIX_RESERVE_MB)", bytes >> 20, free_bytes >> 20,
         o->reserve >> 20);
    return false;
}

size_t denoiser_images(const GaiaOptix* o, size_t pixels) {
    return BUFFERS * pixels * sizeof(float4) + (o->interop ? pixels * 4 * sizeof(unsigned short) : 0);
}

bool denoiser_covers(const GaiaOptix* o) {
    return o->denoiser_ready && o->width <= o->den_width && o->height <= o->den_height;
}

// The denoiser for images up to the current size; 1 when the card has no room for it (the reason in o->error), a
// set-up for a smaller size kept: the preview keeps its denoiser while the image at rest goes without.
int set_up_denoiser(GaiaOptix* o) {
    if (denoiser_covers(o)) return 0;
    if (!o->denoiser) {
        OptixDenoiserOptions options = {};
        options.guideAlbedo          = 1;
        options.guideNormal          = 1;
        options.denoiseAlpha         = OPTIX_DENOISER_ALPHA_MODE_COPY;
        OX(optixDenoiserCreate(o->ox, OPTIX_DENOISER_MODEL_KIND_AOV, &options, &o->denoiser));
    }
    OptixDenoiserSizes sizes;
    OX(optixDenoiserComputeMemoryResources(o->denoiser, o->width, o->height, &sizes));
    const size_t pixels = size_t(o->width) * o->height;
    const size_t need   = sizes.stateSizeInBytes + sizes.withoutOverlapScratchSizeInBytes + denoiser_images(o, pixels);
    const size_t held   = o->denoiser_ready ? o->state_size + o->scratch_size +
                                                denoiser_images(o, size_t(o->den_width) * o->den_height)
                                            : 0;
    if (need > held && !fits(o, need - held)) return 1;
    free_denoiser(o);
    o->state_size   = sizes.stateSizeInBytes;
    o->scratch_size = sizes.withoutOverlapScratchSizeInBytes;
    CU(cuMemAlloc_(&o->state, o->state_size));
    CU(cuMemAlloc_(&o->scratch, o->scratch_size));
    for (auto& d : o->den) CU(cuMemAlloc_(&d, pixels * sizeof(float4)));
    if (o->interop) CU(cuMemAlloc_(&o->halves, pixels * 4 * sizeof(unsigned short)));
    // Set up for this size, it takes any smaller one.
    OX(optixDenoiserSetup(o->denoiser, o->stream, o->width, o->height, o->state, o->state_size, o->scratch,
                          o->scratch_size));
    o->den_width      = o->width;
    o->den_height     = o->height;
    o->denoiser_ready = true;
    return 0;
}

OptixImage2D image_of(const GaiaOptix* o, CUdeviceptr data) {
    OptixImage2D image       = {};
    image.data               = data;
    image.width              = o->width;
    image.height             = o->height;
    image.rowStrideInBytes   = o->width * sizeof(float4);
    image.pixelStrideInBytes = sizeof(float4);
    image.format             = OPTIX_PIXEL_FORMAT_FLOAT4;
    return image;
}

// A device image to or from the array an OpenGL texture is mapped to.
int copy_with_array(GaiaOptix* o, CUarray array, CUdeviceptr data, size_t pixel_bytes, bool to_array) {
    CUDA_MEMCPY2D copy = {};
    if (to_array) {
        copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
        copy.srcDevice     = data;
        copy.srcPitch      = o->width * pixel_bytes;
        copy.dstMemoryType = CU_MEMORYTYPE_ARRAY;
        copy.dstArray      = array;
    } else {
        copy.srcMemoryType = CU_MEMORYTYPE_ARRAY;
        copy.srcArray      = array;
        copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        copy.dstDevice     = data;
        copy.dstPitch      = o->width * pixel_bytes;
    }
    copy.WidthInBytes = o->width * pixel_bytes;
    copy.Height       = o->height;
    CU(cuMemcpy2DAsync_(&copy, o->stream));
    return 0;
}

// The textures from `first`, `count` of them, mapped while the copies run.
int with_textures(GaiaOptix* o, int first, int count, const CUdeviceptr* data, size_t pixel_bytes, bool to_textures) {
    if (!o->interop) return fail(o, "the OpenGL textures are not shared with CUDA");
    for (int i = 0; i < count; ++i)
        if (!o->textures[first + i]) return fail(o, "no texture registered for image %d", first + i);
    CU(cuGraphicsMapResources_(count, o->textures + first, o->stream));
    int result = 0;
    for (int i = 0; i < count && result == 0; ++i) {
        CUarray array = nullptr;
        CUresult r    = cu.cuGraphicsSubResourceGetMappedArray_(&array, o->textures[first + i], 0, 0);
        result        = r == CUDA_SUCCESS ? copy_with_array(o, array, data[i], pixel_bytes, to_textures)
                                          : fail(o, "cuGraphicsSubResourceGetMappedArray: %d", int(r));
    }
    CU(cuGraphicsUnmapResources_(count, o->textures + first, o->stream));
    return result;
}

int launch_kernel(GaiaOptix* o, CUfunction f, void** args) {
    const int count = o->width * o->height;
    CU(cuLaunchKernel_(f, (count + 255) / 256, 1, 1, 256, 1, 1, 0, o->stream, args, nullptr));
    return 0;
}

}  // namespace

extern "C" {

GaiaOptix* gaia_optix_create(const char* trace, size_t trace_len, const char* kernels_ptx, size_t kernels_len,
                             int gl_interop, char* error, size_t error_len) {
    auto give_up = [&](const std::string& why) -> GaiaOptix* {
        if (error && error_len) std::snprintf(error, error_len, "%s", why.c_str());
        return nullptr;
    };
    std::string why;
    if (!load_cuda(why)) return give_up(why);
    GaiaOptix* o = new GaiaOptix;
    auto failed  = [&]() {
        std::string e = o->error;
        gaia_optix_destroy(o);
        return give_up(e);
    };
    {
        CUresult r = cu.cuInit_(0);
        if (r != CUDA_SUCCESS) {
            const char* s = nullptr;
            cu.cuGetErrorString_(r, &s);
            fail(o, "cuInit: %s (%d)", s ? s : "unknown error", int(r));
            return failed();
        }
    }
    if (pick_device(o, gl_interop != 0)) return failed();
    cu.cuDeviceGetName_(o->name, sizeof o->name, o->device);
    if (cu.cuDevicePrimaryCtxRetain_(&o->context, o->device) != CUDA_SUCCESS) {
        o->context = nullptr;
        fail(o, "no CUDA context on %s", o->name);
        return failed();
    }
    int ok = [&]() -> int {
        Current current(o);
        CU(cuStreamCreate_(&o->stream, CU_STREAM_NON_BLOCKING));
        CU(cuEventCreate_(&o->started, CU_EVENT_DEFAULT));
        CU(cuEventCreate_(&o->ended, CU_EVENT_DEFAULT));
        OptixResult r = optixInit();
        if (r != OPTIX_SUCCESS) return fail(o, "the NVIDIA driver has no OptiX %d (optixInit: %d)", OPTIX_VERSION, int(r));
        o->debug = std::getenv("GAIA_OPTIX_DEBUG") != nullptr;
        if (const char* mb = std::getenv("GAIA_OPTIX_RESERVE_MB")) o->reserve = size_t(std::atoll(mb)) << 20;
        OptixDeviceContextOptions options = {};
        options.logCallbackFunction       = log_callback;
        const char* level                 = std::getenv("GAIA_OPTIX_LOG");
        options.logCallbackLevel          = level ? std::atoi(level) : 2;
        options.validationMode = o->debug ? OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_ALL : OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_OFF;
        OX(optixDeviceContextCreate(o->context, &options, &o->ox));
        // GAIA_OPTIX_MODULE: the tracer's programs (OptiX-IR or PTX) from a file instead of the ones built in, to try
        // a change of trace.cu without building the program again.
        std::string module(trace, trace_len);
        if (const char* path = std::getenv("GAIA_OPTIX_MODULE")) {
            std::ifstream in(path, std::ios::binary);
            if (!in) return fail(o, "GAIA_OPTIX_MODULE: cannot read %s", path);
            std::ostringstream text;
            text << in.rdbuf();
            module = text.str();
        }
        if (make_pipeline(o, module)) return -1;
        // cuModuleLoadData reads PTX up to its terminating zero.
        std::string kernels(kernels_ptx, kernels_len);
        CU(cuModuleLoadData_(&o->kernels, kernels.c_str()));
        CU(cuModuleGetFunction_(&o->prepare, o->kernels, "prepare_denoiser"));
        CU(cuModuleGetFunction_(&o->finish, o->kernels, "finish_denoiser"));
        CU(cuMemAlloc_(&o->launch, sizeof(Launch)));
        return 0;
    }();
    if (ok != 0) return failed();
    return o;
}

void gaia_optix_destroy(GaiaOptix* o) {
    if (!o) return;
    if (o->context) {
        Current current(o);
        if (o->stream) cu.cuStreamSynchronize_(o->stream);
        free_images(o);
        if (o->denoiser) optixDenoiserDestroy(o->denoiser);
        for (int i = 0; i < GAIA_MESHES; ++i) {
            release(o->positions[i]);
            release(o->normals[i]);
            release(o->indices[i]);
            release(o->gas[i]);
        }
        release(o->instances);
        release(o->ias);
        release(o->ias_temp);
        release(o->records);
        release(o->launch);
        if (o->pipeline) optixPipelineDestroy(o->pipeline);
        for (auto g : o->groups)
            if (g) optixProgramGroupDestroy(g);
        if (o->module) optixModuleDestroy(o->module);
        if (o->ox) optixDeviceContextDestroy(o->ox);
        if (o->kernels) cu.cuModuleUnload_(o->kernels);
        if (o->started) cu.cuEventDestroy_(o->started);
        if (o->ended) cu.cuEventDestroy_(o->ended);
        if (o->stream) cu.cuStreamDestroy_(o->stream);
    }
    if (o->context) cu.cuDevicePrimaryCtxRelease_(o->device);
    delete o;
}

const char* gaia_optix_error(const GaiaOptix* o) { return o ? o->error.c_str() : "no tracer"; }

int gaia_optix_has_denoiser(const GaiaOptix* o) { return o && denoiser_covers(o) ? 1 : 0; }

int gaia_optix_info(GaiaOptix* o, char* name, size_t name_len, int* interop, size_t* free_bytes, size_t* total_bytes) {
    Current current(o);
    if (name && name_len) std::snprintf(name, name_len, "%s", o->name);
    if (interop) *interop = o->interop ? 1 : 0;
    size_t f = 0, t = 0;
    CU(cuMemGetInfo_(&f, &t));
    if (free_bytes) *free_bytes = f;
    if (total_bytes) *total_bytes = t;
    return 0;
}

int gaia_optix_set_meshes(GaiaOptix* o, const GaiaMesh* meshes, int count) {
    if (count > GAIA_MESHES) return fail(o, "%d meshes, at most %d", count, GAIA_MESHES);
    Current current(o);
    CU(cuStreamSynchronize_(o->stream));
    CUdeviceptr temp = 0;
    size_t temp_size = 0;
    for (int k = 0; k < count; ++k) {
        const GaiaMesh& m = meshes[k];
        if (upload(o, o->positions[k], m.positions, size_t(m.vertex_count) * 12)) return -1;
        if (upload(o, o->normals[k], m.normals, size_t(m.vertex_count) * 12)) return -1;
        if (upload(o, o->indices[k], m.indices, size_t(m.triangle_count) * 12)) return -1;

        OptixBuildInput input             = {};
        input.type                        = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        OptixBuildInputTriangleArray& tri = input.triangleArray;
        const unsigned flags              = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
        tri.vertexBuffers                 = &o->positions[k];
        tri.numVertices                   = m.vertex_count;
        tri.vertexFormat                  = OPTIX_VERTEX_FORMAT_FLOAT3;
        tri.vertexStrideInBytes           = 12;
        tri.indexBuffer                   = o->indices[k];
        tri.numIndexTriplets              = m.triangle_count;
        tri.indexFormat                   = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
        tri.indexStrideInBytes            = 12;
        tri.flags                         = &flags;
        tri.numSbtRecords                 = 1;
        size_t out_size                   = 0;
        release(o->gas[k]);
        if (build_accel(o, input, o->gas[k], out_size, temp, temp_size, o->gas_handle[k])) {
            release(temp);
            return -1;
        }
        CU(cuStreamSynchronize_(o->stream));
        o->params.positions[k] = (const float*)o->positions[k];
        o->params.normals[k]   = (const float*)o->normals[k];
        o->params.indices[k]   = (const unsigned*)o->indices[k];
    }
    release(temp);
    o->meshes = count;
    return 0;
}

int gaia_optix_set_pieces(GaiaOptix* o, const GaiaPiece* pieces, int count) {
    if (count > GAIA_MAX_PIECES) count = GAIA_MAX_PIECES;
    Current current(o);
    std::vector<OptixInstance> instances(count);
    for (int i = 0; i < count; ++i) {
        const GaiaPiece& p = pieces[i];
        if (p.kind < 0 || p.kind >= o->meshes) return fail(o, "piece %d of mesh %d", i, p.kind);
        // The turn round y, then the square: a row-major 3x4 matrix from the piece's space to the world.
        const float c = p.cos, s = p.sin;
        const float m[12] = {c, 0.0f, -s, p.x, 0.0f, 1.0f, 0.0f, 0.0f, s, 0.0f, c, p.z};
        OptixInstance& inst = instances[i];
        std::memset(&inst, 0, sizeof inst);
        std::memcpy(inst.transform, m, sizeof m);
        inst.instanceId        = unsigned(i);
        inst.sbtOffset         = 0;
        inst.visibilityMask    = 255;
        inst.flags             = OPTIX_INSTANCE_FLAG_NONE;
        inst.traversableHandle = o->gas_handle[p.kind];
        o->params.pieces[i]    = p;
    }
    o->params.piece_count = count;
    // The launches still running read the old hierarchy.
    CU(cuStreamSynchronize_(o->stream));
    if (count == 0) {
        o->params.scene = 0;
        return 0;
    }
    if (upload(o, o->instances, instances.data(), instances.size() * sizeof(OptixInstance))) return -1;
    OptixBuildInput input              = {};
    input.type                         = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    input.instanceArray.instances      = o->instances;
    input.instanceArray.numInstances   = unsigned(count);
    if (build_accel(o, input, o->ias, o->ias_size, o->ias_temp, o->ias_temp_size, o->params.scene)) return -1;
    return 0;
}

int gaia_optix_resize(GaiaOptix* o, int width, int height, const unsigned textures[GAIA_IMAGES], int denoiser) {
    if (width <= 0 || height <= 0) return fail(o, "an empty image (%dx%d)", width, height);
    Current current(o);
    CU(cuStreamSynchronize_(o->stream));
    // The textures are made again at each new size: registered again.
    unregister_textures(o);
    o->width            = width;
    o->height           = height;
    const size_t pixels = size_t(width) * height;
    if (pixels > o->accum_pixels) {
        for (auto& a : o->accum) release(a);
        o->accum_pixels = 0;
        if (!fits(o, 3 * pixels * sizeof(float4))) return -1;
        for (auto& a : o->accum) CU(cuMemAlloc_(&a, pixels * sizeof(float4)));
        o->accum_pixels = pixels;
    }
    if (gaia_optix_clear(o)) return -1;
    if (o->interop && textures) {
        for (int i = 0; i < GAIA_IMAGES; ++i) {
            if (!textures[i]) continue;
            CUresult r = cu.cuGraphicsGLRegisterImage_(&o->textures[i], textures[i], GL_TEXTURE_2D_,
                                                       CU_GRAPHICS_REGISTER_FLAGS_NONE);
            if (r != CUDA_SUCCESS) {
                o->textures[i] = nullptr;
                return fail(o, "cuGraphicsGLRegisterImage of texture %u: %d", textures[i], int(r));
            }
        }
    }
    if (denoiser) {
        if (set_up_denoiser(o) < 0) return -1;
    } else {
        free_denoiser(o);
    }
    o->timing    = false;
    o->sample_ms = -1.0f;
    return 0;
}

int gaia_optix_clear(GaiaOptix* o) {
    Current current(o);
    const size_t words = size_t(o->width) * o->height * 4;
    for (auto a : o->accum)
        if (a) CU(cuMemsetD32Async_(a, 0, words, o->stream));
    return 0;
}

int gaia_optix_trace(GaiaOptix* o, const GaiaFrame* frame, int first_sample, int samples) {
    if (!o->accum[0]) return fail(o, "no image: resize first");
    if (samples <= 0) return 0;
    Current current(o);
    Launch& p       = o->params;
    p.radiance      = (float4*)o->accum[0];
    p.guide         = (float4*)o->accum[1];
    p.geometry      = (float4*)o->accum[2];
    p.width         = o->width;
    p.height        = o->height;
    p.first_sample  = first_sample;
    p.samples       = samples;
    p.frame         = *frame;
    // Pageable memory: copied out before the call returns, and read by the launch after the ones before it.
    CU(cuMemcpyHtoDAsync_(o->launch, &p, sizeof p, o->stream));
    const bool timed = !o->timing;
    if (timed) CU(cuEventRecord_(o->started, o->stream));
    OX(optixLaunch(o->pipeline, o->stream, o->launch, sizeof(Launch), &o->sbt, o->width, o->height, 1));
    if (timed) {
        CU(cuEventRecord_(o->ended, o->stream));
        o->timing        = true;
        o->timed_samples = samples;
    }
    return 0;
}

float gaia_optix_sample_ms(GaiaOptix* o) {
    Current current(o);
    if (o->timing && cu.cuEventQuery_(o->ended) == CUDA_SUCCESS) {
        float ms = 0.0f;
        if (cu.cuEventElapsedTime_(&ms, o->started, o->ended) == CUDA_SUCCESS && o->timed_samples > 0)
            o->sample_ms = ms / float(o->timed_samples);
        o->timing = false;
    }
    return o->sample_ms;
}

int gaia_optix_publish(GaiaOptix* o) {
    Current current(o);
    return with_textures(o, GAIA_RADIANCE, 3, o->accum, sizeof(float4), true);
}

int gaia_optix_fetch(GaiaOptix* o) {
    Current current(o);
    return with_textures(o, GAIA_RADIANCE, 3, o->accum, sizeof(float4), false);
}

int gaia_optix_download(GaiaOptix* o, int image, float* out) {
    if (image < 0 || image >= GAIA_IMAGES) return fail(o, "no image %d", image);
    Current current(o);
    CUdeviceptr from = image == GAIA_DENOISED ? o->den[DENOISED] : o->accum[image];
    if (!from) return fail(o, "image %d is not there", image);
    CU(cuMemcpyDtoHAsync_(out, from, size_t(o->width) * o->height * sizeof(float4), o->stream));
    CU(cuStreamSynchronize_(o->stream));
    return 0;
}

int gaia_optix_upload(GaiaOptix* o, int image, const float* in) {
    if (image < 0 || image > GAIA_GEOMETRY) return fail(o, "no accumulation image %d", image);
    Current current(o);
    CU(cuMemcpyHtoDAsync_(o->accum[image], in, size_t(o->width) * o->height * sizeof(float4), o->stream));
    CU(cuStreamSynchronize_(o->stream));
    return 0;
}

int gaia_optix_denoise(GaiaOptix* o) {
    if (!denoiser_covers(o)) return fail(o, "the denoiser was not set up for this size");
    Current current(o);
    int count = o->width * o->height;
    void* prepare_args[] = {&o->accum[0], &o->accum[1], &o->accum[2], &o->den[COLOR], &o->den[ALBEDO],
                            &o->den[NORMAL], &count};
    if (launch_kernel(o, o->prepare, prepare_args)) return -1;

    OptixDenoiserParams params = {};  // the intensity and average colour computed for the whole image
    OptixDenoiserGuideLayer guide = {};
    guide.albedo                  = image_of(o, o->den[ALBEDO]);
    guide.normal                  = image_of(o, o->den[NORMAL]);
    OptixDenoiserLayer layer      = {};
    layer.input                   = image_of(o, o->den[COLOR]);
    layer.output                  = image_of(o, o->den[DENOISED]);
    OX(optixDenoiserInvoke(o->denoiser, o->stream, &params, o->state, o->state_size, &guide, &layer, 1, 0, 0,
                           o->scratch, o->scratch_size));

    // Into the texture through halfs when it is shared; otherwise as floats in place (each pixel reads its own
    // value before writing it), ready for gaia_optix_download(GAIA_DENOISED).
    CUdeviceptr halves = o->interop ? o->halves : 0;
    CUdeviceptr floats = o->interop ? 0 : o->den[DENOISED];
    void* finish_args[] = {&o->den[DENOISED], &o->accum[0], &o->accum[1], &halves, &floats, &count};
    if (launch_kernel(o, o->finish, finish_args)) return -1;
    if (o->interop) return with_textures(o, GAIA_DENOISED, 1, &o->halves, 4 * sizeof(unsigned short), true);
    return 0;
}

}  // extern "C"
