# Quick start / 快速入门

[English README](../README_EN.md) · [中文 README](../README.md) · [Developer guide / 开发指南](development.md)

This walkthrough uses a small deterministic FP32 MatMul model and the public Linux SDK. It targets either K1 or K3 for Default Eager, and K3 for EPC AOT. It is a functional example, not a performance benchmark. OpenHarmony deployment and QEMU validation are described in the [release guide](Release_README.md).

本例使用一个确定性的 FP32 MatMul 模型及公开发布包。Default Eager 可在 K1/K3 Linux 上运行，EPC AOT 以 K3 Linux 为例。该流程用于功能和数值验证，不作为性能基准。OpenHarmony 与 QEMU 部署参照[发布包说明](Release_README.md)。

## 1. Prepare / 准备

Choose the tag on [GitHub Releases](https://github.com/spacemit-com/spacemit-ep/releases); read the corresponding tagged documents for exact dependencies. The commands below use the published `2.1.0-a4` SDK (ORT `1.31.1+spacemit.a0`, SpeRT `0.7.6`) as a concrete example, not a claim that it is always the newest or stable version. Do not mix libraries from different releases.

从 [GitHub Releases](https://github.com/spacemit-com/spacemit-ep/releases) 选择版本，阅读对应 tag 下的文档确认依赖。下面以已经发布的 `2.1.0-a4` 为例，不代表它始终是最新或稳定版本。不要混用不同发版的库。

| Platform / 平台 | Package suffix / 包平台标记 | Use / 用途 |
| --- | --- | --- |
| K1 or K3 Linux (glibc) | `riscv64` | ONNX execution and target EPC runtime / ONNX 推理与设备端 EPC |
| K1 or K3 OpenHarmony (musl) | `riscv64.ohos` | Target-specific libraries and tools / OHOS 目标运行库与工具 |
| Linux x86_64 | `x86_64` | Host build, EPC compilation and debugging / 宿主机编译与调试 |

Linux prebuilt packages require glibc ≥ 2.38 and GLIBCXX_3.4.30 or later. Check the selected release's wheel tag against your Python and platform; do not infer OpenHarmony wheel support from a Linux wheel. EPC standalone execution needs no ORT. See [operator coverage](supported_operators.md) for backend, dtype and shape constraints.

Linux 预编译包需要 glibc ≥ 2.38 及 GLIBCXX_3.4.30 或更新版本；Python 需与对应 wheel 的 ABI 和平台匹配。独立 EPC 运行无需 ORT。具体算子、精度及形状约束见[算子支持表](supported_operators.md)。

On an x86_64 Linux host with Git, curl, GNU tar, SHA-256 tools and Python 3 available, create a working directory whose absolute path has no spaces. Download the two SDKs and their matching separate SpeRT packages (SDKs do **not** include SpeRT). The SpeRT SHA-1 digests below are the integrity checks pinned in [the a4 dependency manifest](https://github.com/spacemit-com/spacemit-ep/blob/2.1.0-a4/cmake/deps.txt).

在具备 Git、curl、GNU tar、校验工具和 Python 3 的 x86_64 Linux 主机上，创建不含空格的工作目录，下载并解压两套 SDK 和独立的 SpeRT（SDK 内不包含 SpeRT）；SpeRT SHA-1 使用 [a4 依赖清单](https://github.com/spacemit-com/spacemit-ep/blob/2.1.0-a4/cmake/deps.txt) 固定的完整性校验值。

```bash
mkdir -p ep-quickstart
cd ep-quickstart
EP_TAG=2.1.0-a4
SPERT_TAG=0.7.6
for platform in x86_64 riscv64; do
    ep="spacemit-ort.${platform}.${EP_TAG}.tar.gz"
    base="https://github.com/spacemit-com/spacemit-ep/releases/download/$EP_TAG"
    curl -fLO "$base/$ep"
    curl -fLO "$base/$ep.sha256"
    sha256sum -c "$ep.sha256" || exit 1
    tar -xzf "$ep"

    spert="spine-runtime.${platform}.${SPERT_TAG}.tar.gz"
    curl -fLO "https://github.com/spacemit-com/spine-runtime/releases/download/$SPERT_TAG/$spert"
    case "$platform" in
        x86_64) spert_sha1=64b42f76d237776ce3ed09681635d09a40073628 ;;
        riscv64) spert_sha1=8773b6a9709a33ff390fe8b35653f4c72b5b730e ;;
    esac
    printf '%s  %s\n' "$spert_sha1" "$spert" | sha1sum -c - || exit 1
    tar -xzf "$spert"
done
export HOST_PACKAGE="$PWD/spacemit-ort.x86_64.$EP_TAG"
export HOST_SPERT="$PWD/spine-runtime.x86_64.$SPERT_TAG"
export DEVICE_PACKAGE="$PWD/spacemit-ort.riscv64.$EP_TAG"
export DEVICE_SPERT="$PWD/spine-runtime.riscv64.$SPERT_TAG"
```

Generate the model and a nonzero input/reference pair on the host. Expected output is `2 * X`; this does not require downloading model weights or an external model zoo.

在主机生成模型及非零输入、参考输出。期望值为 `2 * X`，不需要额外下载模型权重或访问内部 Modelzoo。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install onnx==1.20.1 numpy
.venv/bin/python - <<'PY'
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

root = Path("matmul")
case = root / "test_case_0"
case.mkdir(parents=True, exist_ok=True)
shape = [64, 64]
x = ((np.arange(4096, dtype=np.float32) % 17) - 8).reshape(shape) / 8
w = 2 * np.eye(64, dtype=np.float32)
graph = helper.make_graph(
    [helper.make_node("MatMul", ["X", "W"], ["Y"])],
    "matmul",
    [helper.make_tensor_value_info("X", TensorProto.FLOAT, shape)],
    [helper.make_tensor_value_info("Y", TensorProto.FLOAT, shape)],
    [numpy_helper.from_array(w, "W")],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
model.ir_version = 10
onnx.checker.check_model(model)
onnx.save(model, root / "model.onnx")
np.save(case / "input_0.npy", x)
np.save(case / "output_0.npy", 2 * x)
PY
```

## 2. Default Eager

Copy the unpacked RISC-V SDK directory, unpacked RISC-V SpeRT directory, and `matmul/` to the same working directory on the K1 or K3 Linux device. Run the following **on the device**, not on x86_64:

将已解压的 RISC-V SDK、RISC-V SpeRT 目录和 `matmul/` 复制到 K1 或 K3 Linux 设备的同一工作目录，**在设备端**执行：

```bash
export DEVICE_PACKAGE="$PWD/spacemit-ort.riscv64.2.1.0-a4"
export DEVICE_SPERT="$PWD/spine-runtime.riscv64.0.7.6"
export LD_LIBRARY_PATH="$DEVICE_PACKAGE/lib:$DEVICE_SPERT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SPACEMIT_EP_LIB="$DEVICE_PACKAGE/lib/libonnxruntime_ep_spacemit.so"

# Independent CPU comparison / CPU 对照
"$DEVICE_PACKAGE/bin/onnx_test_runner" -e cpu "$PWD/matmul"

# EP comparison with CPU fallback forbidden / 禁止 CPU fallback 的 EP 对照
"$DEVICE_PACKAGE/bin/onnx_test_runner" \
    -l "$SPACEMIT_EP_LIB" -e SpacemiTExecutionProvider \
    -i "SPACEMIT_EP_IMPL_BACKEND|default SPACEMIT_EP_INTRA_THREAD_NUM|1" \
    -C "session.disable_cpu_ep_fallback|1 session.qdqisint8allowed|1 session.inter_op.allow_spinning|0 session.intra_op.allow_spinning|0" \
    -a 1e-4 -t 1e-4 "$PWD/matmul"
```

Both commands should exit zero with one successful test case and one checked output (expected: 4096 values equal to `2 * X` within the stated tolerances). The second run forbids CPU fallback so that a CPU-only result cannot pass. With arbitrary models, the default configuration allows ORT CPU fallback for unsupported nodes; a successful default run does not establish full EP coverage. Use the [test runner reference](tools/onnx_test_runner/README.md) and [configuration reference](configuration_reference.md) for more options.

两条命令预期都返回 0，成功比较一个用例的一个输出（4096 个元素应在给定容差内符合 `2 * X`）。第二条禁止 CPU fallback，避免 CPU-only 结果被当作 EP 验证通过。实际模型缺省允许 ORT 回退；普通执行成功不能证明全图接管。更多选项见[测试工具](tools/onnx_test_runner/README.md)及[配置参考](configuration_reference.md)。

## 3. EPC AOT

Return to the x86_64 host and the working directory from step 1. Compile for K3 Linux. Download the example [SpacemiT toolchain v1.2.4](https://github.com/spacemit-com/toolchain/releases/tag/v1.2.4) or use the toolchain specified by the selected version's documentation. This example verifies the archive using the digest pinned in the [repository build action](../.github/actions/build-ep/action.yml).

返回第 1 步的 x86_64 主机工作目录，面向 K3 Linux 编译。示例使用 [SpacemiT 工具链 v1.2.4](https://github.com/spacemit-com/toolchain/releases/tag/v1.2.4)，SHA-256 来自[仓库构建 action](../.github/actions/build-ep/action.yml) 中的固定值。其他版本以对应文档为准。

```bash
toolchain="spacemit-toolchain-linux-glibc-x86_64-v1.2.4.tar.xz"
curl -fLO "https://github.com/spacemit-com/toolchain/releases/download/v1.2.4/$toolchain"
printf '%s  %s\n' f93b4a16de8c7cd6a147cddcfb490678e88df35570e178b3164138be28fa06b6 "$toolchain" | sha256sum -c - || exit 1
mkdir -p toolchain
tar -xJf "$toolchain" -C toolchain --strip-components=1
export RISCV_ROOT_PATH="$PWD/toolchain"

# Host compiler and linker search paths / 宿主机编译和链接路径
export LD_LIBRARY_PATH="$HOST_PACKAGE/lib:$HOST_SPERT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CPLUS_INCLUDE_PATH="$HOST_SPERT/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
export LIBRARY_PATH="$HOST_SPERT/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export SPACEMIT_EP_LIB="$HOST_PACKAGE/lib/libonnxruntime_ep_spacemit.so"

# Pass target SpeRT headers and libraries to the cross compiler, not host ones.
# 向交叉编译器传入设备端 SpeRT 的头文件和库，而非主机版本。
cat > device-cxx.sh <<'SH'
#!/usr/bin/env bash
unset CPLUS_INCLUDE_PATH LIBRARY_PATH # Do not inherit host SpeRT search paths.
exec "$RISCV_ROOT_PATH/bin/riscv64-unknown-linux-gnu-g++" \
    -I"$DEVICE_SPERT/include" -L"$DEVICE_SPERT/lib" "$@"
SH
chmod +x device-cxx.sh

"$HOST_PACKAGE/tools/epc_aot/epc_cli" \
    --model "$PWD/matmul/model.onnx" --output bundle-k3 \
    --target spacemit-k3 --threads 4 \
    --options "SPACEMIT_EPC_DEVICE_CXX|$PWD/device-cxx.sh SPACEMIT_EPC_DEVICE_CCPKG_DIR|$HOST_PACKAGE/ccpkg"
```

A successful compile should produce the bundle's `model.json`, `model.so` and `weights.safetensors`. Copy `bundle-k3/` to the K3 Linux device alongside the same-version SDK, device SpeRT, and `matmul/` directory from step 2.

编译成功后预计生成 `model.json`、`model.so` 和 `weights.safetensors`。将 `bundle-k3/` 复制到 K3 Linux 设备第 2 步的同一工作目录，保持 SDK 和 SpeRT 版本匹配。

Use a Python installation compatible with the EPC wheel in the selected SDK (Linux only for the wheel in this example). Run on K3; the standalone runtime needs the external device SpeRT but not ONNX Runtime:

在 K3 上使用与 EPC wheel 匹配的 Python（示例为 Linux），独立 runtime 依赖外部的设备端 SpeRT，但不需要 ORT。

```bash
export DEVICE_PACKAGE="$PWD/spacemit-ort.riscv64.2.1.0-a4"
export DEVICE_SPERT="$PWD/spine-runtime.riscv64.0.7.6"
export LD_LIBRARY_PATH="$DEVICE_PACKAGE/lib:$DEVICE_SPERT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

python3 -m venv .venv
.venv/bin/python -m pip install numpy
.venv/bin/python -m pip install --no-index \
    --find-links "$DEVICE_PACKAGE/python" spacemit-epc

.venv/bin/python - <<'PY'
import numpy as np
import spacemit_epc

x = np.load("matmul/test_case_0/input_0.npy")
expected = np.load("matmul/test_case_0/output_0.npy")
with spacemit_epc.InferenceSession("bundle-k3") as session:
    name = session.get_inputs()[0].name
    results = session.run(None, {name: x})
    assert len(results) == 1
    assert results[0].dtype == expected.dtype
    np.testing.assert_allclose(results[0], expected, rtol=1e-4, atol=1e-4)
    print("EPC output matches reference:", results[0].shape)
PY
```

Expected output / 预期输出：

```text
EPC output matches reference: (64, 64)
```

For application integration, C/C++ deployment or cross-compiling for OpenHarmony, see the [release guide](Release_README.md) and [English samples](samples/README.md) / [中文示例](samples/README_CN.md). Recompile EPC bundles when updating the relevant ABI or compiler/runtime bundle; see [EPC compatibility guidance](tile_compiler/spine_epc_runtime.md).
