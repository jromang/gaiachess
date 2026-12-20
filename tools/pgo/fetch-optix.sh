#!/bin/bash
# Fetches what the feature `studio-optix` builds with, into a directory of its own:
# NVIDIA's CUDA compiler (nvcc, from the CUDA redistributable archives: nvcc, the
# runtime and CRT headers, NVVM, CCCL) and the OptiX headers (github.com/NVIDIA/optix-dev).
# Both are under NVIDIA's licences: fetched at build time, never committed.
#
# Usage: ./tools/pgo/fetch-optix.sh <directory>
# Prints CUDA_PATH and OPTIX_ROOT, and appends them to $GITHUB_ENV in a workflow.
# Host: Linux or Windows (Git Bash), x86-64. On Windows, nvcc also needs MSVC's cl.exe:
# build.rs hands it the one the cc crate finds.
set -euo pipefail

DEST="${1:?usage: $0 <directory>}"
# The archives of redistrib_13.4.3.json, CCCL with its own version.
declare -A VERSION=(
    [cuda_nvcc]=13.4.92 [cuda_cudart]=13.4.92 [cuda_crt]=13.4.92 [libnvvm]=13.4.92 [cccl]=13.3.4.3.1
)
OPTIX_TAG=v9.1.0
REDIST=https://developer.download.nvidia.com/compute/cuda/redist

case "$(uname -s)" in
    Linux)              PLATFORM=linux-x86_64;   EXT=tar.xz ;;
    MINGW*|MSYS*|CYGWIN*) PLATFORM=windows-x86_64; EXT=zip ;;
    *) echo "fetch-optix: unsupported host $(uname -s)" >&2; exit 1 ;;
esac

declare -A SHA256=(
    [cuda_nvcc/linux-x86_64]=60998f40cc9df5826b2a846e2dcc328133fbc5ef539398ce0a21cf5dcac7193d
    [cuda_cudart/linux-x86_64]=0ac5dbc538d04e9983bc493b410cce4b459e1ee9f5f6654b6464ef7b3e14a8b5
    [cuda_crt/linux-x86_64]=c969e61ded12dbf0cf20ace72867f1622ec0e8ea1e1d305e27761012025f7aaa
    [libnvvm/linux-x86_64]=0e619cf3d5b27f7c812665599ca9761fc296e56129b24a85d822a5d8a1a3bd75
    [cccl/linux-x86_64]=6b7516074f42f80dd3feb9c11318c8e1c5ab56cdd9f18fff4c5ace2e7e0a8209
    [cuda_nvcc/windows-x86_64]=23950047aa5405993129a982a99924b4e6d5eb9bc312300030f3afd9b3b49ea4
    [cuda_cudart/windows-x86_64]=621a70c4778287b1abf8c27c61b841d797fda2aeff01033374dd19624bcfa249
    [cuda_crt/windows-x86_64]=a38e3aa75e259128a1c7fb46e706182e4babca407cd3f3c447d21ab7fb14c7fd
    [libnvvm/windows-x86_64]=64fa39ad6332d6c40a02115d64827272f6befbc86e50568254f44d37d924e10b
    [cccl/windows-x86_64]=17d0ca1592c0dfc974a5fc39f470a6b7bae40da239e3e19bd0752017735acbca
)

mkdir -p "$DEST"
DEST="$(cd "$DEST" && pwd)"
CUDA="$DEST/cuda"
WORK="$DEST/archives"
mkdir -p "$CUDA" "$WORK"

for component in cuda_nvcc cuda_cudart cuda_crt libnvvm cccl; do
    name="$component-$PLATFORM-${VERSION[$component]}-archive"
    file="$WORK/$name.$EXT"
    if [ ! -f "$file" ]; then
        curl --fail --retry 3 --silent --show-error -L -o "$file.part" \
            "$REDIST/$component/$PLATFORM/$name.$EXT"
        mv "$file.part" "$file"
    fi
    echo "${SHA256[$component/$PLATFORM]}  $file" | sha256sum -c --quiet - || {
        echo "fetch-optix: $name.$EXT does not match its SHA-256" >&2
        rm -f "$file"
        exit 1
    }
    rm -rf "${WORK:?}/$name"
    if [ "$EXT" = zip ]; then
        # The Git Bash of the Windows runners lost unzip (v4.5.2, 2026-12-20): Python's
        # zipfile does the same job and is on every runner.
        if command -v unzip > /dev/null; then
            unzip -q "$file" -d "$WORK"
        else
            "$(command -v python3 || command -v python)" -m zipfile -e "$file" "$WORK"
        fi
    else
        tar -xf "$file" -C "$WORK"
    fi
    # Each archive holds one directory, bin/ include/ lib/ nvvm/…: merged into one tree.
    cp -a "$WORK/$name/." "$CUDA/"
    rm -rf "${WORK:?}/$name"
done

if [ ! -f "$DEST/optix/include/optix.h" ]; then
    rm -rf "$DEST/optix"
    git clone --quiet --depth 1 --branch "$OPTIX_TAG" https://github.com/NVIDIA/optix-dev.git "$DEST/optix"
fi

test -f "$CUDA/include/cuda.h" || { echo "fetch-optix: no cuda.h in $CUDA" >&2; exit 1; }
"$CUDA/bin/nvcc" --version | tail -1

if [ "$PLATFORM" = windows-x86_64 ]; then
    CUDA_OUT=$(cygpath -w "$CUDA")
    OPTIX_OUT=$(cygpath -w "$DEST/optix")
else
    CUDA_OUT="$CUDA"
    OPTIX_OUT="$DEST/optix"
fi
echo "CUDA_PATH=$CUDA_OUT"
echo "OPTIX_ROOT=$OPTIX_OUT"
if [ -n "${GITHUB_ENV:-}" ]; then
    echo "CUDA_PATH=$CUDA_OUT" >> "$GITHUB_ENV"
    echo "OPTIX_ROOT=$OPTIX_OUT" >> "$GITHUB_ENV"
fi
