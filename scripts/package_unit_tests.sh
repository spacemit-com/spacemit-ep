#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Package compiled C++ unit test binaries, runtime shared libraries, and test
# runner scripts into a self-contained, SHA-256-verified archive so downstream
# CI jobs (x86_64 and K3 riscv64) can execute unit tests directly from build
# artifacts without rebuilding or checking out the repository.
#
# Usage:
#   bash scripts/package_unit_tests.sh <x86_64|riscv64> <build_dir> <install_dir> <output_dir>

set -euo pipefail

if [[ $# -ne 4 ]]; then
    echo "Usage: $0 <x86_64|riscv64> <build_dir> <install_dir> <output_dir>" >&2
    exit 1
fi

PLATFORM="$1"
BUILD_DIR="$(cd "$2" && pwd -P)"
INSTALL_DIR="$(cd "$3" && pwd -P)"
OUTPUT_DIR="$4"

case "$PLATFORM" in
    x86_64 | riscv64) ;;
    *)
        echo "ERROR: unsupported unit-test package platform: $PLATFORM (expected x86_64 or riscv64)" >&2
        exit 1
        ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd -P)"

STAGING="$(mktemp -d "${TMPDIR:-/tmp}/unit-tests-${PLATFORM}.XXXXXX")"
chmod 755 "$STAGING"
cleanup() {
    rm -rf "$STAGING"
}
trap cleanup EXIT

mkdir -p "$STAGING/bin" "$STAGING/lib" "$STAGING/scripts"

TEST_BINARIES=(
    "test/framework/spacemit_ep_test_framework"
    "test/optimizer/spacemit_ep_test_optimizer"
    "test/backend/default/spacemit_ep_test_backend_default"
    "test/contrib_ops/spacemit_ep_test_contrib_ops"
    "test/spine_kernel_ext/spacemit_ep_test_spine_kernel_ext"
)

for rel in "${TEST_BINARIES[@]}"; do
    src="$BUILD_DIR/$rel"
    if [[ ! -x "$src" ]]; then
        echo "ERROR: missing compiled unit test binary: $src" >&2
        exit 1
    fi
    cp -a "$src" "$STAGING/bin/"
done

copy_libs_matching() {
    local dir="$1"
    local pattern="$2"
    local matched=0
    local nullglob_was_set=0
    shopt -q nullglob && nullglob_was_set=1
    shopt -s nullglob
    if [[ -d "$dir" ]]; then
        for lib in "$dir"/$pattern; do
            cp -a "$lib" "$STAGING/lib/"
            matched=1
        done
    fi
    if [[ $nullglob_was_set -eq 0 ]]; then
        shopt -u nullglob
    fi
    return $((matched == 0))
}

# 1. libspacemit_core.so* and libonnxruntime_ep_spacemit.so* from installed SDK (fallback: build tree)
if ! copy_libs_matching "$INSTALL_DIR/lib" 'libspacemit_core.so*'; then
    copy_libs_matching "$BUILD_DIR/src/spine_kernel_ext" 'libspacemit_core.so*' || {
        echo "ERROR: could not locate libspacemit_core.so* in $INSTALL_DIR/lib or $BUILD_DIR/src/spine_kernel_ext" >&2
        exit 1
    }
fi
if ! copy_libs_matching "$INSTALL_DIR/lib" 'libonnxruntime_ep_spacemit.so*'; then
    copy_libs_matching "$BUILD_DIR/src" 'libonnxruntime_ep_spacemit.so*' || {
        echo "ERROR: could not locate libonnxruntime_ep_spacemit.so* in $INSTALL_DIR/lib or $BUILD_DIR/src" >&2
        exit 1
    }
fi

# 2. libonnxruntime.so* from ONNXRUNTIME_INSTALL_DIR override, CMakeCache.txt, or FetchContent SDK
ORT_CANDIDATES=()
if [[ -n "${ONNXRUNTIME_INSTALL_DIR:-}" ]]; then
    ORT_CANDIDATES+=("${ONNXRUNTIME_INSTALL_DIR}/lib" "${ONNXRUNTIME_INSTALL_DIR}/lib64")
fi
if [[ -f "$BUILD_DIR/CMakeCache.txt" ]]; then
    CACHED_ORT_DIR="$(sed -n 's/^ONNXRUNTIME_INSTALL_DIR:[^=]*=//p' "$BUILD_DIR/CMakeCache.txt" | tail -n 1)"
    if [[ -n "$CACHED_ORT_DIR" ]]; then
        ORT_CANDIDATES+=("${CACHED_ORT_DIR}/lib" "${CACHED_ORT_DIR}/lib64")
    fi
fi
ORT_CANDIDATES+=(
    "$BUILD_DIR/_deps/onnxruntime_sdk-src/lib"
    "$BUILD_DIR/_deps/onnxruntime_sdk-src/lib64"
)

ORT_LIB_FOUND=0
for ort_dir in "${ORT_CANDIDATES[@]}"; do
    if copy_libs_matching "$ort_dir" 'libonnxruntime.so*'; then
        ORT_LIB_FOUND=1
        break
    fi
done
if [[ $ORT_LIB_FOUND -ne 1 ]]; then
    echo "ERROR: could not locate libonnxruntime.so* for $PLATFORM" >&2
    exit 1
fi

# 3. libspert.so* from FetchContent spine_runtime SDK
SPERT_LIB_FOUND=0
shopt -s nullglob
for spert_dir in "$BUILD_DIR"/_deps/spine_runtime*/lib "$BUILD_DIR"/_deps/spine_runtime*/lib64; do
    if copy_libs_matching "$spert_dir" 'libspert.so*'; then
        SPERT_LIB_FOUND=1
        break
    fi
done
shopt -u nullglob
if [[ $SPERT_LIB_FOUND -ne 1 ]]; then
    echo "ERROR: could not locate libspert.so* in $BUILD_DIR/_deps/spine_runtime*/lib" >&2
    exit 1
fi

# Verify mandatory SONAME targets exist in staged lib/
VERSION_STR="$(tr -d '[:space:]' < "$REPO_ROOT/VERSION_NUMBER")"
CORE_MAJOR="${VERSION_STR%%.*}"
if [[ ! "$CORE_MAJOR" =~ ^[0-9]+$ ]]; then
    echo "ERROR: could not parse major version from VERSION_NUMBER: '$VERSION_STR'" >&2
    exit 1
fi
for required_so in "libspacemit_core.so.${CORE_MAJOR}" "libonnxruntime_ep_spacemit.so" libonnxruntime.so.1 libspert.so.1; do
    if [[ ! -e "$STAGING/lib/$required_so" ]]; then
        echo "ERROR: missing required SONAME library in bundle: lib/$required_so" >&2
        exit 1
    fi
done

# Strip ELF test binaries and shared libraries (matching release-package-spacemit-ort.sh)
# to keep cross-border CI artifact transfers compact.
STRIP_CMD="${STRIP:-}"
if [[ -z "$STRIP_CMD" ]]; then
    if [[ "$PLATFORM" == "x86_64" || "$(uname -m)" == "riscv64" ]]; then
        STRIP_CMD="strip"
    elif [[ -n "${RISCV_ROOT_PATH:-}" && -x "${RISCV_ROOT_PATH}/bin/riscv64-unknown-linux-gnu-strip" ]]; then
        STRIP_CMD="${RISCV_ROOT_PATH}/bin/riscv64-unknown-linux-gnu-strip"
    elif [[ -f "$BUILD_DIR/CMakeCache.txt" ]]; then
        CACHED_GCC="$(grep -Eo '/[^[:space:]]+/riscv64-unknown-linux-gnu-gcc' "$BUILD_DIR/CMakeCache.txt" | head -n 1 || true)"
        if [[ -n "$CACHED_GCC" && -x "$(dirname "$CACHED_GCC")/riscv64-unknown-linux-gnu-strip" ]]; then
            STRIP_CMD="$(dirname "$CACHED_GCC")/riscv64-unknown-linux-gnu-strip"
        fi
    fi
fi
if [[ -z "$STRIP_CMD" ]] && command -v riscv64-unknown-linux-gnu-strip > /dev/null 2>&1; then
    STRIP_CMD="riscv64-unknown-linux-gnu-strip"
fi
if [[ -z "$STRIP_CMD" ]] || ! command -v "$STRIP_CMD" > /dev/null 2>&1; then
    echo "ERROR: could not locate strip tool for $PLATFORM (set STRIP or RISCV_ROOT_PATH)" >&2
    exit 1
fi

while IFS= read -r -d '' elf_file; do
    chmod u+w "$elf_file"
    "$STRIP_CMD" "$elf_file"
done < <(
    find "$STAGING/bin" -maxdepth 1 -type f -print0
    find "$STAGING/lib" -maxdepth 1 -type f -name '*.so*' -print0
)

cp -a "$SCRIPT_DIR/check_gtest_results.py" "$STAGING/scripts/"
cp -a "$SCRIPT_DIR/run_unit_tests.sh" "$STAGING/scripts/"
chmod +x "$STAGING/scripts/run_unit_tests.sh"

GIT_SHA="${GITHUB_SHA:-$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)}"
cat > "$STAGING/manifest.txt" <<EOF
platform=$PLATFORM
git_sha=$GIT_SHA
EOF

(
    cd "$STAGING"
    mapfile -t HASH_FILES < <(
        find bin lib scripts -maxdepth 1 -type f | LC_ALL=C sort
    )
    sha256sum "${HASH_FILES[@]}" > SHA256SUMS.txt
)

ARCHIVE_NAME="unit-tests-${PLATFORM}.tar.xz"
ARCHIVE_PATH="$OUTPUT_DIR/$ARCHIVE_NAME"
# Place the large statically-linked test binaries adjacent in the tar stream and
# compress with a 64 MiB LZMA2 dictionary for cross-binary deduplication.
tar -C "$STAGING" -cf - \
    bin/spacemit_ep_test_backend_default \
    bin/spacemit_ep_test_framework \
    bin/spacemit_ep_test_optimizer \
    bin/spacemit_ep_test_spine_kernel_ext \
    bin/spacemit_ep_test_contrib_ops \
    lib scripts manifest.txt SHA256SUMS.txt \
    | xz -6 --lzma2=dict=64MiB -T1 > "$ARCHIVE_PATH"
(
    cd "$OUTPUT_DIR"
    sha256sum "$ARCHIVE_NAME" > "${ARCHIVE_NAME}.sha256"
)

echo "Packaged $ARCHIVE_PATH ($(du -h "$ARCHIVE_PATH" | cut -f1))"
cat "$OUTPUT_DIR/${ARCHIVE_NAME}.sha256"
