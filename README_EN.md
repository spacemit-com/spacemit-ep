<div align="center">
  <img src="doc/assets/spacemit-ep.svg" width="96" height="96" alt="SpacemiT EP">

  <h1>SpacemiT-ExecutionProvider</h1>

  <p><strong>Inference acceleration plugin integration for SpacemiT RISC-V AI chips</strong></p>

  <p>
    <a href="https://github.com/spacemit-com/spacemit-ep/tags"><img src="https://img.shields.io/github/v/tag/spacemit-com/spacemit-ep?sort=date&amp;include_prereleases&amp;label=version&amp;color=blue" alt="Latest GitHub tag"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT"></a>
    <a href="doc/Release_README.md"><img src="https://img.shields.io/badge/ONNX%20Runtime-%3E%3D1.31.1-purple" alt="ONNX Runtime >= 1.31.1"></a>
    <a href="doc/configuration_reference.md#常用-provider-options"><img src="https://img.shields.io/badge/RISC--V-K1%20%2F%20K3-orange?logo=riscv&amp;logoColor=white" alt="RISC-V K1 / K3"></a>
    <a href="doc/Release_README.md#包形态与目录"><img src="https://img.shields.io/badge/OS-Linux%20%7C%20OpenHarmony%20-0078D4" alt="OS: Linux | OpenHarmony (OHOS)"></a>
  </p>

  <p>
    <a href="#architecture">Architecture</a> ·
    <a href="#supported-models">Supported Models</a> ·
    <a href="#quick-start">Quick Start</a> ·
    <a href="#documentation">Documentation</a> ·
    <a href="#contributing">Contributing</a>
  </p>

  <p>
    <a href="README.md">简体中文</a>
  </p>
</div>

---

## Introduction

SpacemiT-ExecutionProvider accelerates model inference on SpacemiT K1 and K3 devices, supporting Linux and OpenHarmony. It currently integrates with ONNX Runtime: you can run ONNX models directly through SpacemiT EP, or compile models into EPC bundles for standalone deployment.

The frontend adapter layer imports model graphs into a shared graph representation. The execution backend and underlying runtime are independent of the frontend framework interface, so additional inference frameworks can be integrated later by adding new adapter layers.

## Architecture

<div align="center">
  <a href="doc/assets/architecture.svg">
    <img src="doc/assets/architecture.svg" width="760" alt="Frontend adapters feed SpineGraph and PIR. Default Eager dispatches operators, while EPC AOT generates bundles through TileCompiler and deploys them to the standalone EPC runtime. Both paths share Core, SpeRT, and optimized kernels on K1 and K3. Dashed lines mark frontend extension directions.">
  </a>
</div>

## Deployment Modes

| Mode | Deployment Artifact | Device-side Execution |
| --- | --- | --- |
| **Default Eager** | ONNX model | Load SpacemiT EP through the ONNX Runtime plugin interface and run offloaded subgraphs with the Default backend. Nodes not claimed by the EP can be assigned to the CPU by ORT. |
| **EPC AOT** | EPC bundle compiled for the target device | Use the standalone EPC runtime and accompanying core libraries through C/C++ or Python. ONNX Runtime is not required on the device. |

## Supported Models

- **Precision** includes FP32, FP16, and INT8 QDQ that satisfies operator constraints. For operator, type, and shape applicability, see the [ONNX operator support table](doc/supported_operators.md).
- **Shapes**: Default Eager supports static models and dynamic shapes that satisfy operator conditions. EPC AOT requires model input and output shapes to be fixed at compile time and the whole graph to be compilable by TileCompiler.
- **Model examples** include ResNet-18 for image classification and the [YOLO detection sample using an EPC bundle](doc/samples/README_CN.md#epc_yolo_testpy). For measurement and publication rules of model benchmarks, see the [Model Benchmark Protocol](doc/tile_compiler/model_benchmark.md).

## Quick Start

First install [spine-runtime 0.7.6](https://github.com/spacemit-com/spine-runtime/releases/tag/0.7.6) for the matching platform on both the host and the device, and make sure the dynamic loader can find `libspert.so.1`.
The SDK, ccpkg, and Python wheel do not include SpeRT. EPC compilation also requires SpeRT headers and link libraries for the host and target compilers; see [Build Tools and Kits](doc/Release_README.md#编译工具与-kit).

### Default Eager

On the target device, extract the release package matching the architecture and operating system (Linux / OpenHarmony), and run the commands from the package root.
Set `MODEL_PATH` to the ONNX model to run.

```bash
export LD_LIBRARY_PATH="$PWD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SPACEMIT_EP_LIB="$PWD/lib/libonnxruntime_ep_spacemit.so"
./bin/onnxruntime_ep_demo --model "$MODEL_PATH" \
    --options 'SPACEMIT_EP_IMPL_BACKEND|default' --runs 5
```

The demo uses all-zero inputs by default. For application integration, see the [C++](doc/Release_README.md#c-接入) and [Python](doc/Release_README.md#python-接入) examples. To compare accuracy or measure performance with real inputs, see [`onnx_test_runner`](doc/Release_README.md#onnx_test_runner-精度测试) and [ONNX Runtime performance testing](doc/Release_README.md#onnx-runtime-性能测试).

### EPC AOT

**Build on the host.** The following example cross-compiles for K3 from an x86_64 Linux host. Set `HOST_PACKAGE` to the extracted x86_64 release package directory, `RISCV_ROOT_PATH` to the RISC-V GCC toolchain root, and `MODEL_PATH` to a static ONNX model path.

```bash
"$HOST_PACKAGE/tools/epc_aot/epc_cli" \
    --model "$MODEL_PATH" --output bundle-k3 --threads 4 --target spacemit-k3 \
    --options "SPACEMIT_EPC_DEVICE_CXX|$RISCV_ROOT_PATH/bin/riscv64-unknown-linux-gnu-g++ SPACEMIT_EPC_DEVICE_CCPKG_DIR|$HOST_PACKAGE/ccpkg"
```

**Run on K3.** Extract the device release package matching the version of the build tools, and place `bundle-k3/` and `input_0.npy` in the package root.
This example uses a single-input model; the NPY file's shape and dtype must match the bundle's input signature. Install the EPC wheel that matches the device and Python ABI.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install python/spacemit_epc-*.whl
```

From the package root, run the following code with `.venv/bin/python`.

```python
import numpy as np
import spacemit_epc

with spacemit_epc.InferenceSession("bundle-k3") as session:
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: np.load("input_0.npy")})
```

For the compilation toolchain (including Linux and OpenHarmony cross-compilation), standalone C++ deployment, and Python runtime requirements, see [EPC Build Tools and Kits](doc/Release_README.md#编译工具与-kit), [Standalone C++ Deployment](doc/Release_README.md#c-独立部署), and [Standalone Python Inference](doc/Release_README.md#python-独立推理).

## Documentation

| Need | Document |
| --- | --- |
| Install the release package, integrate into an application, run test tools | [Release Package Guide](doc/Release_README.md) |
| Configure the backend, threading, and debug options | [Configuration Reference](doc/configuration_reference.md) |
| Run the C++, Python, and YOLO samples | [Samples Guide](doc/samples/README_CN.md) |
| Register custom ORT operators | [Custom Operator Sample](doc/samples/README_CN.md#onnxruntime_custom_op_demo) |
| Build from source and understand the architecture | [Documentation Index](doc/README.md) · [Development Guide](doc/development.md) |

## Contributing

To report a suspected security issue or sensitive information leak, follow the [Security Reporting Guide](SECURITY.md) and report it privately.
For general questions, open an Issue. Merge Requests that improve the code, operator support, and documentation are welcome.
When reporting model compatibility issues, include the target device, model precision, reproduction commands, and error messages.
For branch, commit, and verification requirements, see the [Contribution Guide](doc/CONTRIBUTING.md).

## License

The project is primarily licensed under the [MIT License](LICENSE). For attribution and licensing of third-party code such as PaddlePaddle and CINN, see [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) and [LICENSES/](LICENSES/).
