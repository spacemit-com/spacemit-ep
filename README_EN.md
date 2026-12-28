<div align="center">
  <img src="doc/assets/spacemit-ep.svg" width="96" height="96" alt="SpacemiT EP">

  <h1>SpacemiT-ExecutionProvider</h1>

  <p><strong>Inference acceleration plugin integration for SpacemiT RISC-V AI chips</strong></p>

  <p>
    <a href="https://github.com/spacemit-com/spacemit-ep/releases"><img src="https://img.shields.io/github/v/tag/spacemit-com/spacemit-ep?sort=date&amp;include_prereleases&amp;label=version&amp;color=blue" alt="Latest GitHub tag"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT"></a>
    <a href="doc/Release_README.md"><img src="https://img.shields.io/badge/ONNX%20Runtime-%3E%3D1.31.1-purple" alt="ONNX Runtime >= 1.31.1"></a>
    <a href="doc/configuration_reference.md#常用-provider-options"><img src="https://img.shields.io/badge/RISC--V-K1%20%2F%20K3-orange?logo=riscv&amp;logoColor=white" alt="RISC-V K1 / K3"></a>
    <a href="doc/Release_README.md#包形态与目录"><img src="https://img.shields.io/badge/OS-Linux%20%7C%20OpenHarmony%20-0078D4" alt="OS: Linux | OpenHarmony (OHOS)"></a>
  </p>

  <p>
    <a href="#architecture">Architecture</a> ·
    <a href="#supported-models">Supported Models</a> ·
    <a href="#models--benchmarks">Models &amp; Benchmarks</a> ·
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

> This branch documents development on `main`. For prebuilt packages, select a version from [GitHub Releases](https://github.com/spacemit-com/spacemit-ep/releases) and consult the documentation at that release tag. Use the matching EP, ORT, SpeRT and EPC compiler/runtime components; new options on `main` may not exist in earlier packages.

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
- **Model examples** include ResNet-18 for image classification and the [YOLO detection sample using an EPC bundle](doc/samples/README.md#epc_yolo_testpy). For measurement and publication rules of model benchmarks, see the [Model Benchmark Protocol](doc/tile_compiler/model_benchmark.md).

## Models & Benchmarks

See the [benchmark repository](https://github.com/spacemit-com/spacemit-ep-benchmark) for the test methodology. Use the [model and case index](https://github.com/spacemit-com/spacemit-ep-benchmark/blob/main/cases/README.md) to find model sources, input shapes and test cases, then check the [dashboard](https://spacemit-com.github.io/spacemit-ep-benchmark/) for measurements.

Each result applies only to the model, precision, hardware, backend, commit and environment tested. A listing does not guarantee coverage of every configuration or predict performance or compatibility for other models.

## Quick Start

Start with the [bilingual quick-start guide](doc/quick_start.md). It covers selecting and verifying Linux release archives, preparing SpeRT, generating a reproducible ONNX model, and checking actual inference results.

### Default Eager

Install the matching SDK and SpeRT on a K1 / K3 Linux device, then run an ONNX model through the standard ONNX Runtime Plugin EP API. The example disables CPU fallback to distinguish a successful run from full EP coverage. Applications may keep CPU fallback enabled. See [Default Eager quick start](doc/quick_start.md#2-default-eager).

### EPC AOT

On an x86_64 Linux host, prepare the matching SDK, target toolchain, and host/target SpeRT development packages. Compile a static ONNX model to an EPC bundle and deploy it on the target. The device does not need ONNX Runtime, but it does need matching core, EPC runtime, and SpeRT libraries. See [EPC AOT quick start](doc/quick_start.md#3-epc-aot).

## Documentation

The quick-start and contribution guides include English instructions. Detailed technical references and release notes below are currently maintained primarily in Chinese.

| Need | Document |
| --- | --- |
| Install the release package, integrate into an application, run test tools | [Release Package Guide](doc/Release_README.md) |
| Configure the backend, threading, and debug options | [Configuration Reference](doc/configuration_reference.md) |
| Run the C++, Python, and YOLO samples | [Samples Guide](doc/samples/README.md) |
| Register custom ORT operators | [Custom Operator Sample](doc/samples/README.md#onnxruntime_custom_op_demo) |
| Build from source and understand the architecture | [Documentation Index](doc/README.md) · [Development Guide](doc/development.md) |

## Contributing

To report a suspected security issue or sensitive information leak, follow the [Security Reporting Guide](SECURITY.md) and report it privately.
For general questions, open a [GitHub Issue](https://github.com/spacemit-com/spacemit-ep/issues). Pull requests (PRs) that improve the code, operator support, and documentation are welcome.
When reporting model compatibility issues, include the target device, model precision, reproduction commands, and error messages.
For branch, commit, and verification requirements, see the [Contribution Guide](CONTRIBUTING.md).

## License

The project is primarily licensed under the [MIT License](LICENSE). For attribution and licensing of third-party code such as PaddlePaddle and CINN, see [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) and [LICENSES/](LICENSES/).
