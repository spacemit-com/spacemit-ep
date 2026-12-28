<div align="center">
  <img src="doc/assets/spacemit-ep.svg" width="96" height="96" alt="SpacemiT EP">

  <h1>SpacemiT-ExecutionProvider</h1>

  <p><strong>面向 SpacemiT RISC-V AI 芯片的推理加速插件集成</strong></p>

  <p>
    <a href="https://github.com/spacemit-com/spacemit-ep/releases"><img src="https://img.shields.io/github/v/tag/spacemit-com/spacemit-ep?sort=date&amp;include_prereleases&amp;label=version&amp;color=blue" alt="Latest GitHub tag"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT"></a>
    <a href="doc/Release_README.md"><img src="https://img.shields.io/badge/ONNX%20Runtime-%3E%3D1.31.1-purple" alt="ONNX Runtime >= 1.31.1"></a>
    <a href="doc/configuration_reference.md#常用-provider-options"><img src="https://img.shields.io/badge/RISC--V-K1%20%2F%20K3-orange?logo=riscv&amp;logoColor=white" alt="RISC-V K1 / K3"></a>
    <a href="doc/Release_README.md#包形态与目录"><img src="https://img.shields.io/badge/OS-Linux%20%7C%20OpenHarmony%20-0078D4" alt="OS: Linux | OpenHarmony (OHOS)"></a>
  </p>

  <p>
    <a href="#架构">架构</a> ·
    <a href="#支持的模型">模型支持</a> ·
    <a href="#模型与基准测试">模型与基准测试</a> ·
    <a href="#快速开始">快速开始</a> ·
    <a href="#文档列表">文档</a> ·
    <a href="#参与贡献">参与贡献</a>
  </p>

  <p>
    <a href="README_EN.md">English</a>
  </p>
</div>

---

## 简介

> 本分支文档描述 `main` 正在开发的代码。下载预编译包请从 [GitHub Releases](https://github.com/spacemit-com/spacemit-ep/releases) 选择版本，并阅读该 Release 对应 tag 下的说明。EP、ORT、SpeRT 及 EPC 编译/运行库应使用该版本要求的配套组件；不要将 `main` 的新增配置直接用于早期发布包。

SpacemiT-ExecutionProvider 为 SpacemiT K1、K3 设备提供模型推理加速，支持 Linux 与 OpenHarmony 系统。当前接入 ONNX Runtime，
支持通过 SpacemiT EP 直接运行 ONNX 模型，也支持将模型编译成 EPC bundle 后独立部署。

前端适配层负责将模型图导入共享图表示。执行后端和底层运行时独立于前端框架接口，
后续可通过新增适配层接入其他推理框架。

## 架构

<div align="center">
  <a href="doc/assets/architecture.svg">
    <img src="doc/assets/architecture.svg" width="760" alt="前端适配层接入 SpineGraph 和 PIR。Default Eager 派发算子，EPC AOT 通过 TileCompiler 生成 bundle 并部署到独立 EPC 运行时。两条路径在 K1 和 K3 上共享 Core、SpeRT 与优化内核。虚线标出前端扩展方向。">
  </a>
</div>

## 部署方式

| 模式 | 部署产物 | 设备端运行方式 |
| --- | --- | --- |
| **Default Eager** | ONNX 模型 | 通过 ONNX Runtime 插件接口加载 SpacemiT EP，使用 Default 后端执行已接管的子图。未接管的节点可由 ORT 分配给 CPU。 |
| **EPC AOT** | 为目标设备编译的 EPC bundle | 使用独立 EPC 运行时及配套 core，通过 C/C++ 或 Python 接入。设备端无需安装 ONNX Runtime。 |

## 支持的模型

- **精度**包括 FP32、FP16 和符合算子约束的 INT8 QDQ。算子、类型和形状的适用条件见 [ONNX 算子支持表](doc/supported_operators.md)。
- **形状**方面，Default Eager 支持静态模型和符合算子条件的动态形状。EPC AOT 要求模型的输入和输出形状在编译时确定，且 TileCompiler 能编译整图。
- **模型示例**包括图像分类的 ResNet-18 和[使用 EPC bundle 的 YOLO 检测示例](doc/samples/README_CN.md#epc_yolo_testpy)。模型基准的测量与发布规范见[模型基准协议](doc/tile_compiler/model_benchmark.md)。

## 模型与基准测试

在[基准测试仓库](https://github.com/spacemit-com/spacemit-ep-benchmark)查看测试方法，用[模型与用例速查表](https://github.com/spacemit-com/spacemit-ep-benchmark/blob/main/cases/README.md)查找模型来源、输入规格和用例，再到[结果看板](https://spacemit-com.github.io/spacemit-ep-benchmark/)查看实测数据。

每条结果仅适用于当次测试的模型、精度、硬件、后端、代码提交（commit）和测试环境。用例收录不代表所有配置均已验证，也不保证其他模型的性能或兼容性。

## 快速开始

首次使用请阅读 [中英双语快速入门](doc/quick_start.md)，其中包含 Linux 发布包获取与 SHA-256 校验、SpeRT 依赖准备、可再现的最小 ONNX 模型以及实际结果检查。

### Default Eager

在 K1 / K3 Linux 设备上安装匹配的发布包和 SpeRT，通过 ONNX Runtime 标准 Plugin EP 运行模型。入门示例显式关闭 CPU fallback，以区分模型可运行与全图 EP 接管；常规应用可保留 CPU fallback。详见 [Default Eager 快速入门](doc/quick_start.md#2-default-eager)。

### EPC AOT

在 x86_64 Linux 主机准备匹配的 SDK、目标工具链及主机/设备 SpeRT 开发包，将静态 ONNX 模型编译为 EPC bundle，再部署到目标设备。设备无需安装 ORT，但必须使用匹配版本的 core、EPC runtime 与 SpeRT。详见 [EPC AOT 快速入门](doc/quick_start.md#3-epc-aot)。

## 文档列表

| 需求 | 文档 |
| --- | --- |
| 安装发布包、接入应用、运行测试工具 | [发布包使用说明](doc/Release_README.md) |
| 配置后端、线程和调试参数 | [配置参数参考](doc/configuration_reference.md) |
| 运行 C++、Python 和 YOLO 示例 | [示例指南](doc/samples/README_CN.md) |
| 注册 ORT 自定义算子 | [自定义算子示例](doc/samples/README_CN.md#onnxruntime_custom_op_demo) |
| 从源码构建、了解架构 | [文档索引](doc/README.md) · [开发指南](doc/development.md) |

## 参与贡献

疑似安全问题或敏感信息泄露，请按[安全报告指南](SECURITY.md)私下报告。
一般问题可通过 [GitHub Issue](https://github.com/spacemit-com/spacemit-ep/issues) 反馈，也欢迎通过 Pull Request（PR）改进代码、算子支持和文档。
反馈模型兼容性问题时，请附上目标设备、模型精度、复现命令和错误信息。
分支、提交和验证要求见[贡献指南](CONTRIBUTING.md)。

## 许可证

项目主要采用 [MIT License](LICENSE)。PaddlePaddle、CINN 等第三方代码的归属与许可见
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) 和 [LICENSES/](LICENSES/)。
