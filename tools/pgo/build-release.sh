#!/bin/bash
# Full release build of GaiaChess for Linux and Windows (x86-64).
# Builds all variants (PeSTO + NNUE) with PGO.
# Profiles on native Linux, cross-compiles Windows with the same profiles.
#
# Usage: ./tools/pgo/build-release.sh [--linux-only|--windows-only|--console-only|--studio-only] [net.nnue] [extra-features]
# Examples:
#   ./tools/pgo/build-release.sh                           # Linux + Windows
#   ./tools/pgo/build-release.sh --linux-only              # Linux only
#   ./tools/pgo/build-release.sh --console-only            # Windows console engine only
#   ./tools/pgo/build-release.sh --studio-only             # studio only (this host's platform)
#   ./tools/pgo/build-release.sh nets/gen1.nnue spsa       # Custom net + SPSA
#   PGO_SKIP=1 ./tools/pgo/build-release.sh                # Same variants, no PGO
#
# Output: individual binaries in the output directory (OUTPUT_DIR)
#   Linux:   OUTPUT_DIR/gaiachess-linux-{suffix}
#   Windows: OUTPUT_DIR/gaiachess-windows-{suffix}.exe
#
# Prerequisites:
#   - llvm-profdata
#   - For Windows: mingw-w64-gcc, rustup target x86_64-pc-windows-gnu
#   - For the studio (Windows and Linux): CUDA_PATH and OPTIX_ROOT (tools/pgo/fetch-optix.sh),
#     or STUDIO_OPTIX=0 for a studio without OptiX
set -euo pipefail

# --- Arguments ---
# The platform is decided by the host, not by a flag: PGO requires running the
# instrumented binary, and Rust profiles do not survive a change of target
# triple (see build-common.sh). --linux-only / --windows-only are kept as
# assertions — they state which platform the caller believes it is on, and fail
# loudly when that is wrong, rather than silently building the other one.
# --console-only builds the Windows console engine alone (see below), and leaves
# the other binaries already in the output directory where they are; --studio-only,
# the same for the studio of the host's platform, Windows or Linux.
EXPECT_PLATFORM=""
CONSOLE_ONLY=0
STUDIO_ONLY=0
case "${1:-}" in
    --linux-only)   EXPECT_PLATFORM=linux;   shift ;;
    --windows-only) EXPECT_PLATFORM=windows; shift ;;
    --console-only) EXPECT_PLATFORM=windows; CONSOLE_ONLY=1; shift ;;
    --studio-only)  STUDIO_ONLY=1; shift ;;
esac

cd "$(dirname "$0")/../.."
ROOT_DIR="$(pwd)"
source "./defaults.conf"
if [ -f ./defaults.local.conf ]; then source ./defaults.local.conf; fi
source "./tools/pgo/build-common.sh"

NET="${1:-$DEFAULT_NET}"
EXTRA_FEATURES="${2:-}"

case "$HOST_TARGET" in
    *windows*) PLATFORM=windows ;;
    *)         PLATFORM=linux ;;
esac

if [ -n "$EXPECT_PLATFORM" ] && [ "$EXPECT_PLATFORM" != "$PLATFORM" ]; then
    echo "Error: --${EXPECT_PLATFORM}-only was requested but this host builds '$PLATFORM'." >&2
    echo "       Windows binaries must be built on a Windows runner: profiles" >&2
    echo "       collected on Linux do not apply to a Windows binary." >&2
    exit 1
fi

if [ "$CONSOLE_ONLY" = 1 ] || [ "$STUDIO_ONLY" = 1 ]; then
    VARIANTS_ALL=()
fi

PGO_DIR="${PGO_DIR:-${TMPDIR:-/tmp}/gaiachess-pgo-release}"

# --- Checks ---

if [ "$PGO_SKIP" != 1 ]; then
    LLVM_PROFDATA=$(find_llvm_profdata) || exit 1
fi
VERSION=$(read_cargo_version)

# Check NNUE network
if [ ! -f "$NET" ]; then
    echo "Error: network '$NET' not found"
    exit 1
fi

# --- Output directory ---
# Only clear this platform's binaries: the two platforms are now produced by two
# different jobs that may share an output directory.
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT_DIR/var/output/gaiachess-${VERSION}}"
mkdir -p "$OUTPUT_DIR"
if [ "$CONSOLE_ONLY" = 1 ]; then
    rm -f "$OUTPUT_DIR/gaiachess-${PLATFORM}-console${EXE_SUFFIX}"
elif [ "$STUDIO_ONLY" = 1 ]; then
    rm -f "$OUTPUT_DIR/gaiachess-${PLATFORM}-studio${EXE_SUFFIX}"
else
    rm -f "$OUTPUT_DIR"/gaiachess-${PLATFORM}-*
fi

# Add extra features if requested
augment_features() {
    local features="$1"
    if [ -n "$EXTRA_FEATURES" ] && [[ "$features" == *nnue* ]]; then
        echo "$features,$EXTRA_FEATURES"
    else
        echo "$features"
    fi
}

echo "=== GaiaChess Release Build ==="
echo "  Version:    $VERSION"
echo "  Network:    $NET"
echo "  Platform:   $PLATFORM (native, $HOST_TARGET)"
if [ "$CONSOLE_ONLY" = 1 ]; then
    echo "  Variants:   console only"
elif [ "$STUDIO_ONLY" = 1 ]; then
    echo "  Variants:   studio only"
else
    echo "  Variants:   ${#VARIANTS_ALL[@]} (${#VARIANTS_PESTO[@]} PeSTO + ${#VARIANTS_NNUE[@]} NNUE)"
fi
echo "  PGO_SDE:    $PGO_SDE"
if [ "$PGO_SKIP" = 1 ]; then
    echo "  PGO:        skipped (PGO_SKIP=1)"
fi
echo

TOTAL=${#VARIANTS_ALL[@]}
CURRENT=0
FAILED=()

for variant in "${VARIANTS_ALL[@]}"; do
    CURRENT=$((CURRENT + 1))
    parse_variant "$variant"
    V_FEATURES=$(augment_features "$V_FEATURES")
    variant_final="$V_SUFFIX|$V_CPU|$V_EXTRA|$V_FEATURES"

    echo
    echo "============================================================"
    echo "=== [$CURRENT/$TOTAL] $V_SUFFIX ==="
    echo "============================================================"

    # --- Build natively for this host ---
    if build_pgo_native "$variant_final" "$PGO_DIR"; then
        cp "$NATIVE_BIN" "$OUTPUT_DIR/gaiachess-${PLATFORM}-${V_SUFFIX}${EXE_SUFFIX}"
    else
        echo "FAILED: $V_SUFFIX ($PLATFORM)"
        FAILED+=("$V_SUFFIX-$PLATFORM")
    fi
done

# --- Windows only: console-subsystem engine for ChessBase GUIs ---
# ChessBase loaders (Fritz "Install UCI module") refuse to launch a
# GUI-subsystem executable: the process is never created, the dialog just
# stays empty (measured 2026-08-22). So Windows ships one extra binary built
# without the board (--no-default-features): same universal baseline, same
# runtime dispatch and PGO, linked as a console application. Universal only —
# anyone on a pre-2013 CPU running Fritz is on their own.
if [ "$PLATFORM" = windows ] && [ "$STUDIO_ONLY" != 1 ]; then
    console_features=$(augment_features "nnue,syzygy,nalimov,gaiatb,online-tb")
    console_variant="console|x86-64-v3|--cfg gaia_dist $X86_LLVM_ARGS|$console_features"

    echo
    echo "============================================================"
    echo "=== [extra] console (ChessBase-compatible, universal) ==="
    echo "============================================================"

    if build_pgo_native "$console_variant" "$PGO_DIR" --no-default-features; then
        cp "$NATIVE_BIN" "$OUTPUT_DIR/gaiachess-${PLATFORM}-console${EXE_SUFFIX}"
    else
        echo "FAILED: console ($PLATFORM)"
        FAILED+=("console-$PLATFORM")
    fi
fi

# --- The studio interface: Windows, and Linux with --studio-only ---
# The `universal` engine with the studio (egui, a path-traced 3D board) in place of
# the pixel-art board: a build with both features opens the studio. Same baseline,
# dispatch and PGO; it profiles itself, since the extra feature changes the crate's
# metadata hash and with it every mangled name a profile is keyed on. OptiX traces
# and denoises its board on an NVIDIA card (OpenGL elsewhere): built with nvcc and
# NVIDIA's headers, from CUDA_PATH and OPTIX_ROOT (tools/pgo/fetch-optix.sh).
# On Linux the studio is built alone, by --studio-only, on an older system than the
# other binaries: Rust's std links pidfd_spawnp (glibc 2.39) into any program that
# spawns a process, and the studio spawns its engine; glibc 2.38's headers also turn
# atoi into __isoc23_strtol. Built next to universal and compat, the studio would
# not start on Debian 12 or Ubuntu 22.04, where those two do.
if [ "$CONSOLE_ONLY" != 1 ] && { [ "$PLATFORM" = windows ] || [ "$STUDIO_ONLY" = 1 ]; }; then
    studio_features=$(augment_features "nnue,syzygy,nalimov,gaiatb,online-tb,gui-studio")
    if [ "${STUDIO_OPTIX:-1}" != 0 ]; then
        studio_features="$studio_features,studio-optix"
    fi
    studio_variant="studio|x86-64-v3|--cfg gaia_dist $X86_LLVM_ARGS|$studio_features"

    echo
    echo "============================================================"
    echo "=== [extra] studio (3D interface, universal) ==="
    echo "============================================================"

    if build_pgo_native "$studio_variant" "$PGO_DIR"; then
        cp "$NATIVE_BIN" "$OUTPUT_DIR/gaiachess-${PLATFORM}-studio${EXE_SUFFIX}"
    else
        echo "FAILED: studio ($PLATFORM)"
        FAILED+=("studio-$PLATFORM")
    fi
fi

# --- Results ---
echo
echo "=== Produced binaries ==="
ls -lh "$OUTPUT_DIR"/gaiachess-*
echo

# --- Duplicate check ---
# Two variants producing byte-identical binaries means one of them was not
# actually rebuilt. This is how the 4.2.0 release shipped `avx512` as a copy of
# `bmi2`: the build had failed, and the stale binary was copied under the new
# name. Distinct target-cpu/target-feature settings must yield distinct output.
echo "=== Checking for duplicate binaries ==="
DUPES=$(md5sum "$OUTPUT_DIR"/gaiachess-* | sort | uniq -Dw32)
if [ -n "$DUPES" ]; then
    echo "ERROR: identical binaries produced for different variants:"
    echo "$DUPES"
    echo "A variant was not rebuilt — check the build log for a failure above."
    exit 1
fi
echo "  all binaries distinct"
echo

if [ ${#FAILED[@]} -gt 0 ]; then
    echo "=== WARNING: ${#FAILED[@]} variant(s) failed ==="
    for f in "${FAILED[@]}"; do
        echo "  - $f"
    done
    exit 1
else
    echo "=== Done: all variants built in $OUTPUT_DIR ==="
fi
