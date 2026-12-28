#!/bin/bash
set -euo pipefail

# bash release-package-spacemit-ort.sh <platform> [build_type] [--with-ort|--without-ort]
usage() {
    echo "Usage: $0 <riscv64|x86_64|riscv64.clang|riscv64.ohos> [build_type] [--with-ort|--without-ort]" >&2
    echo "  --with-ort     Overlay ONNX Runtime SDK and SpacemiT-EP install trees (default)." >&2
    echo "  --without-ort  Package SpacemiT-EP install tree only, without ONNX Runtime." >&2
}

if [[ $# -lt 1 ]]; then
    usage
    exit 1
fi

EP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARC_PLATFORM=$1
shift

BUILD_TYPE=Release
BUNDLE_ORT=1
if [[ $# -gt 0 && "$1" != -* ]]; then
    BUILD_TYPE=$1
    shift
fi
for arg in "$@"; do
    case "${arg}" in
        --with-ort) BUNDLE_ORT=1 ;;
        --without-ort) BUNDLE_ORT=0 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: ${arg}" >&2; usage; exit 1 ;;
    esac
done

TOOLCHAIN_NAME=""
case "${ARC_PLATFORM}" in
    riscv64) EP_BUILD_ARCH=rv64; TOOLCHAIN_NAME=linux_riscv64.toolchain.cmake ;;
    riscv64.clang) EP_BUILD_ARCH=rv64-clang; TOOLCHAIN_NAME=linux_riscv64.clang.toolchain.cmake ;;
    riscv64.ohos) EP_BUILD_ARCH=rv64-ohos; TOOLCHAIN_NAME=oh_riscv64.toolchain.cmake ;;
    x86_64) EP_BUILD_ARCH=x86_64 ;;
    *) echo "Unknown platform: ${ARC_PLATFORM}" >&2; exit 1 ;;
esac

BUILD_DIR="${SPACEMIT_EP_BUILD_ROOT:-${EP_ROOT}/build}/${EP_BUILD_ARCH}/${BUILD_TYPE}"
EP_INSTALL_DIR="${SPACEMIT_EP_INSTALL_DIR:-${BUILD_DIR}/installed}"
if [[ ! -d "${EP_INSTALL_DIR}/include" || ! -d "${EP_INSTALL_DIR}/lib" ]]; then
    echo "SPACEMIT_EP_INSTALL_DIR must contain an installed SpacemiT-EP SDK: ${EP_INSTALL_DIR}" >&2
    exit 1
fi
EP_INSTALL_DIR="$(cd "${EP_INSTALL_DIR}" && pwd)"

ORT_INSTALL_DIR=""
ORT_INCLUDE_DIR=""
if [[ ${BUNDLE_ORT} -eq 1 ]]; then
    ORT_INSTALL_DIR="${ONNXRUNTIME_INSTALL_DIR:-}"
    if [[ -z "${ORT_INSTALL_DIR}" && -f "${BUILD_DIR}/CMakeCache.txt" ]]; then
        ORT_INSTALL_DIR="$(sed -n 's/^ONNXRUNTIME_INSTALL_DIR:[^=]*=//p' "${BUILD_DIR}/CMakeCache.txt" | tail -n 1)"
    fi
    if [[ -z "${ORT_INSTALL_DIR}" ]]; then
        echo "Set ONNXRUNTIME_INSTALL_DIR or build with scripts/build.sh first so CMakeCache.txt records the SDK." >&2
        exit 1
    fi
    if [[ ! -d "${ORT_INSTALL_DIR}/include" || ! -d "${ORT_INSTALL_DIR}/lib" ]]; then
        echo "ONNXRUNTIME_INSTALL_DIR must contain an installed ONNX Runtime SDK: ${ORT_INSTALL_DIR}" >&2
        exit 1
    fi
    ORT_INSTALL_DIR="$(cd "${ORT_INSTALL_DIR}" && pwd)"
    ORT_INCLUDE_DIR="${ORT_INSTALL_DIR}/include"
    if [[ ! -f "${ORT_INCLUDE_DIR}/onnxruntime_c_api.h" ]]; then
        ORT_INCLUDE_DIR="${ORT_INCLUDE_DIR}/onnxruntime"
    fi
    if [[ ! -f "${ORT_INCLUDE_DIR}/onnxruntime_c_api.h" ]]; then
        echo "ONNXRUNTIME_INSTALL_DIR must contain the public ORT headers." >&2
        exit 1
    fi
fi

VERSION_NUMBER=$(tr -d '[:space:]' < "${EP_ROOT}/VERSION_NUMBER")
if [[ ${BUNDLE_ORT} -eq 1 ]]; then
    PACKAGE_BASE="spacemit-ort"
    PACKAGE_DESC="SpacemiT ORT ${ARC_PLATFORM} release package (with ONNX Runtime)"
    BUNDLE_ORT_JSON="true"
else
    PACKAGE_BASE="spacemit-ep"
    PACKAGE_DESC="SpacemiT EP ${ARC_PLATFORM} release package (without ONNX Runtime)"
    BUNDLE_ORT_JSON="false"
fi
PACKAGE_NAME="${PACKAGE_BASE}.${ARC_PLATFORM}.${VERSION_NUMBER}"
RELEASE_ROOT="${SPACEMIT_EP_RELEASE_ROOT:-${EP_ROOT}/release}"
mkdir -p "${RELEASE_ROOT}"
RELEASE_ROOT="$(cd "${RELEASE_ROOT}" && pwd)"
PKG_DIR="${RELEASE_ROOT}/${PACKAGE_NAME}"
GIT_COMMIT_ID=$(git -C "${EP_ROOT}" rev-parse HEAD)

STRIP_CMD="${STRIP:-strip}"
if [[ -z "${STRIP:-}" && "${ARC_PLATFORM}" != x86_64 && "$(uname -m)" != riscv64 ]]; then
    if [[ "${ARC_PLATFORM}" == riscv64.ohos ]]; then
        : "${RISCV_OHOS_ROOT_PATH:?set RISCV_OHOS_ROOT_PATH to the target OHOS toolchain root}"
        STRIP_CMD="${RISCV_OHOS_ROOT_PATH}/bin/llvm-strip"
    elif [[ "${ARC_PLATFORM}" == riscv64 ]]; then
        : "${RISCV_ROOT_PATH:?set RISCV_ROOT_PATH to the target toolchain root}"
        STRIP_CMD="${RISCV_ROOT_PATH}/bin/riscv64-unknown-linux-gnu-strip"
    else
        : "${RISCV_ROOT_PATH:?set RISCV_ROOT_PATH to the target toolchain root}"
        STRIP_CMD="${RISCV_ROOT_PATH}/bin/llvm-strip"
    fi
fi
command -v "${STRIP_CMD}" > /dev/null

rm -rf "${PKG_DIR}"
mkdir -p "${PKG_DIR}"/{bin,include,lib,scripts,tools}

cp "${EP_ROOT}/VERSION_NUMBER" "${EP_ROOT}/LICENSE" "${PKG_DIR}/"
cp -r "${EP_ROOT}/THIRD-PARTY-NOTICES.md" "${EP_ROOT}/LICENSES" "${PKG_DIR}/"
cp "${EP_ROOT}/doc/Release_README.md" "${PKG_DIR}/README.md"
cat > "${PKG_DIR}/manifest.json" <<MANIFEST
{
    "manifest_version": 3,
    "name": "${PACKAGE_BASE}",
    "version": "${VERSION_NUMBER}",
    "description": "${PACKAGE_DESC}",
    "arch": "${ARC_PLATFORM}",
    "bundle_ort": ${BUNDLE_ORT_JSON},
    "package": "${PACKAGE_NAME}",
    "git_commit_id": "${GIT_COMMIT_ID}"
}
MANIFEST

# ── 1. Overlay SpacemiT-EP install tree (bin/ is curated explicitly below) ──
for entry in cc_env.sh ccpkg include lib python samples tools; do
    if [[ -e "${EP_INSTALL_DIR}/${entry}" ]]; then
        cp -a "${EP_INSTALL_DIR}/${entry}" "${PKG_DIR}/"
    fi
done

# ── 2. Optionally overlay ONNX Runtime install tree ──
if [[ ${BUNDLE_ORT} -eq 1 ]]; then
    # The pinned binary SDKs omit notices. Only use the source-tag fallback
    # for known libraries, never silently apply it to a custom SDK.
    notices="${ORT_NOTICES_DIR:-$ORT_INSTALL_DIR}"
    if [[ -z "${ORT_NOTICES_DIR:-}" && ! -e "$notices/LICENSE" && ! -e "$notices/ThirdPartyNotices.txt" ]]; then
        notices="${EP_ROOT}/thirdparty/onnxruntime"
        digest=$(sha256sum "${ORT_INSTALL_DIR}/lib/libonnxruntime.so")
        if ! grep -q "^${digest%% *}  " "$notices/libonnxruntime.sha256"; then
            echo "Unknown ORT SDK. Set ORT_NOTICES_DIR to its matching notice directory." >&2
            exit 1
        fi
    fi
    mkdir -p "${PKG_DIR}/LICENSES/onnxruntime"
    for file in LICENSE ThirdPartyNotices.txt; do
        if [[ ! -s "$notices/$file" ]]; then
            echo "Missing $notices/$file. Set ORT_NOTICES_DIR to the matching notice directory." >&2
            exit 1
        fi
        cp "$notices/$file" "${PKG_DIR}/LICENSES/onnxruntime/"
    done
    mkdir -p "${PKG_DIR}/include/onnxruntime"
    cp -a "${ORT_INCLUDE_DIR}/." "${PKG_DIR}/include/onnxruntime/"
    cp -a "${ORT_INSTALL_DIR}/lib/." "${PKG_DIR}/lib/"
    if [[ -f "${ORT_INSTALL_DIR}/bin/onnxruntime_perf_test" ]]; then
        cp "${ORT_INSTALL_DIR}/bin/onnxruntime_perf_test" "${PKG_DIR}/bin/"
    else
        echo "SDK does not include optional tool: onnxruntime_perf_test"
    fi
fi

# ── 3. Populate bin/ with only the selected runnable binaries ──
cp "${EP_INSTALL_DIR}/bin/onnxruntime_ep_demo" \
    "${EP_INSTALL_DIR}/bin/onnx_test_runner" "${PKG_DIR}/bin/"

# ── 4. Place epc_cli under tools/epc_aot/ ──
if [[ -f "${EP_INSTALL_DIR}/lib/libspacemit_epc_runtime.so" && -d "${EP_INSTALL_DIR}/ccpkg" ]]; then
    mkdir -p "${PKG_DIR}/tools/epc_aot"
    if [[ -f "${EP_INSTALL_DIR}/tools/epc_aot/epc_cli" ]]; then
        cp "${EP_INSTALL_DIR}/tools/epc_aot/epc_cli" "${PKG_DIR}/tools/epc_aot/"
    elif [[ -f "${EP_INSTALL_DIR}/bin/epc_cli" ]]; then
        cp "${EP_INSTALL_DIR}/bin/epc_cli" "${PKG_DIR}/tools/epc_aot/"
    else
        echo "Installed EPC/CINN SDK is missing epc_cli (expected under tools/epc_aot/ or bin/)." >&2
        exit 1
    fi
fi

# ── 5. Release helper scripts ──
cp "${EP_ROOT}/scripts/"build_samples*.sh "${PKG_DIR}/scripts/"
if [[ -n "${TOOLCHAIN_NAME}" ]]; then
    cp "${EP_ROOT}/cmake/${TOOLCHAIN_NAME}" "${PKG_DIR}/scripts/"
fi

# ── 6. Strip ELF binaries and shared libraries (skip cmake/pkgconfig text files) ──
while IFS= read -r -d '' binary; do
    "${STRIP_CMD}" "${binary}"
done < <(
    find "${PKG_DIR}/bin" -type f -print0
    if [[ -d "${PKG_DIR}/tools/epc_aot" ]]; then
        find "${PKG_DIR}/tools/epc_aot" -type f -print0
    fi
    find "${PKG_DIR}/lib" -maxdepth 1 -type f -name '*.so*' -print0
)

tar -C "${RELEASE_ROOT}" -zcf "${RELEASE_ROOT}/${PACKAGE_NAME}.tar.gz" "${PACKAGE_NAME}"
(
    cd "${RELEASE_ROOT}"
    sha256sum "${PACKAGE_NAME}.tar.gz" > "${PACKAGE_NAME}.tar.gz.sha256"
)
echo "Package: ${RELEASE_ROOT}/${PACKAGE_NAME}.tar.gz"
