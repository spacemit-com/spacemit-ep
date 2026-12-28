# SpacemiT-EP 文档

[产品首页](../README.md) · [English README](../README_EN.md)

`main` 下的文档描述开发版本。发布包用户请从 [Releases](https://github.com/spacemit-com/spacemit-ep/releases) 进入对应 tag 的文档。

## 使用与部署

| 文档 | 内容 |
| --- | --- |
| [Quick Start / 快速入门](quick_start.md) | 下载、依赖、Default Eager / EPC AOT 最小模型验证 |
| [发布包使用说明](Release_README.md) | 安装、C++ / Python 接入、精度及性能测试、EPC 部署 |
| [算子支持表](supported_operators.md) | Default 和 TileCompiler 的算子、精度和形状约束 |
| [配置参数参考](configuration_reference.md) | 后端选择、运行线程、编译和调试选项 |
| [示例指南](samples/README_CN.md) · [English](samples/README.md) | ONNX 推理、EPC 推理、YOLO 图像检测 |
| [ONNX 测试工具](tools/onnx_test_runner/README.md) · [EPC 工具](tools/README.md) | 模型编译、精度对比和数据集格式 |

## 模型与基准测试 / Models & Benchmarks

[基准测试仓库](https://github.com/spacemit-com/spacemit-ep-benchmark)提供测试方法和配置。[模型与用例速查表](https://github.com/spacemit-com/spacemit-ep-benchmark/blob/main/cases/README.md)列出模型来源、输入规格及用例入口。[结果看板](https://spacemit-com.github.io/spacemit-ep-benchmark/)中的数据仅对应实测模型、精度、硬件、后端、代码提交（commit）和测试环境，不能据此推断所有模型的支持范围或性能。

## 开发与贡献

| 文档 | 内容 |
| --- | --- |
| [开发指南](development.md) · [贡献入口](../CONTRIBUTING.md) · [详细贡献规范](CONTRIBUTING.md) | 公开源码构建、依赖、分支命名、PR 与提交要求 |
| [项目架构](architecture.md) | 模块职责、依赖边界和执行流程 |
| [Default 算子开发指南](operator_development_guide.md) · [PIR 算子定义](pir_op_def.md) | 算子导入、实现、注册与验证 |
| [TileCompiler](tile_compiler/README.md) · [MLIR 后端](mlir_backend.md) | 编译器、运行时及后端设计 |
| [内核接口参考](okf-helper/references/INDEX.md) | 内核 ABI、布局、精度与支持范围 |
| 扩展内核 | [Scalar](spine_kernel_ext/scalar.md)、[RVV](spine_kernel_ext/rvv.md)、[IME1](spine_kernel_ext/ime1.md)、[IME2](spine_kernel_ext/ime2.md) 和[基准记录](spine_kernel_ext/benchmark.md) |
| [测试目录与目标](testing/README.md) | 定向单测、[优化器测试约定](testing/tile_compiler_optimizer.md)和[算子基准](testing/contrib_benchmarks.md) |
| [工程经验库](experience/index.md) · [维护指南](experience/README.md) | 通过技术机制检索已解决问题、失败反例和复验方法（Open Knowledge Format v0.2） |
| [安全报告](../SECURITY.md) | 安全问题的保密报告、材料脱敏和披露边界 |
| [OCR 审查规则](ocr_review.md) | 项目审查范围和规则验证 |

## 维护者与内部基础设施

以下文档涉及 CI 管理、板卡调度、内部 NFS Modelzoo 或发布凭据。公开贡献者无需具备内部访问权限即可开始本地开发与提交 PR。

| 文档 | 内容 |
| --- | --- |
| [整模型 CI](ci_test.md) · [CI 运行器配置](testing/ci_runner.md) · [Modelzoo 管理](modelzoo_management.md) | 用例分片、golden 数据、测试与报告、发布权限 |
| [GitHub Actions](../.github/workflows/build.yml) | 公共构建与测试结果，以实际运行状态为准 |
