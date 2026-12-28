# 贡献指南

本指南适用于开发者和 Agent，说明开发分支、Pull Request（PR）、代码风格和提交要求。
公开贡献者请从[仓库贡献入口](../CONTRIBUTING.md)开始，通过 GitHub fork + PR 向 `main` 提交；内部 GitLab 工作流中的等价 Merge Request（MR）沿用本指南。
项目通用规则以 [AGENTS.md](../AGENTS.md) 为准；本指南补充面向贡献者的具体约定。
构建环境和命令见 [开发指南](development.md#源码构建)。

发现疑似安全问题或凭据泄露时，按[安全报告指南](../SECURITY.md)私下联系维护者。普通 Issue、PR 和自动评审中仅保留可公开的脱敏信息。

## 工作范围

- 在开发分支完成修改，通过 PR 合入 `main`。不直接向主线提交开发改动。
- 一个分支和一个 PR 对应一个明确任务，避免混入无关重构、格式化或依赖升级。
- 修改前阅读相关接口、调用方、共享工具和设计文档，说明目标、约束及验证方式。
- 优先采用满足需求的简单实现，复用现有类型和工具，避免重复实现、无实际需求的抽象及模型专用硬编码。
- 不重写或强推已经共享的提交历史。

## 分支命名

新建并推送的开发分支使用以下两种格式：

```text
agent/<type>/<topic>
<user_name>/<type>/<topic>
```

- Agent 开发的分支必须使用 `agent/` 前缀，包括开发者委托 Agent 完成的工作。
- 公开贡献者使用自己的 GitHub 用户名作为前缀（小写）；内部开发者可以沿用姓名完整拼音（小写、无声调）。
- `type` 只能取下表中的小写枚举值。
- `topic` 使用小写英文单词和数字，以单个 `-` 分隔；不使用空格、下划线或中文。
- 需要关联 Issue 时，可以在主题前添加编号，例如 `agent/fix/123-library-loading`。
- `main`、`release/*` 等由维护者管理，不作为日常开发分支。

| 类型 | 用途 |
|------|------|
| `feat` | 新功能、新算子、新接口 |
| `fix` | 缺陷修复 |
| `refactor` | 保持预期行为的结构调整、重命名、模块拆分 |
| `perf` | 性能或内存占用优化 |
| `test` | 测试用例、测试框架调整 |
| `docs` | 文档、贡献指南、开发规范 |
| `build` | 构建、依赖、打包、工具链调整 |
| `ci` | 流水线和自动化检查调整 |
| `chore` | 无法归入上述类型的维护工作 |
| `revert` | 回退已有变更 |

重构统一使用 `refactor`，缺陷修复统一使用 `fix`。紧急程度通过 PR 标签体现，
不增加 `bugfix`、`hotfix` 等同义分支类型。

```text
agent/refactor/frontend-layout
agent/perf/reduce-buffer-allocation
<user_name>/fix/conv-padding
<user_name>/docs/contributing-guide
```

<a name="mr-标题"></a>

## PR 标题

标题格式为一个模块标签加英文描述：

```text
[MODULE] English summary
```

`MODULE` 只能取以下枚举值，必须全部大写：

| 枚举 | 适用范围 |
|------|----------|
| `OPERATOR` | 算子实现、算子支持能力、算子派发 |
| `FRAMEWORK` | frontend、graph、optimizer、executor、backend、core、utils 及整体架构 |
| `COMPILER` | TileCompiler、MLIR、编译优化与代码生成 |
| `KERNEL` | 底层计算内核、RVV/IME 实现、kernel 扩展 |
| `PLUGIN` | 自定义插件接口、注册、加载及插件示例 |
| `LLM` | LLM 引擎及相关集成 |
| `BUILD` | CMake、工具链、依赖管理、SDK 和 Python 打包 |
| `CI` | 流水线、自动化检查及 CI 配置 |
| `SCRIPTS` | 开发、部署、发布等辅助脚本 |
| `TOOLS` | EPC CLI、模型检查器等独立工具 |
| `TEST` | 专门的测试用例、测试框架调整 |
| `DOCS` | 文档、贡献指南、开发规范 |

- 只能使用一个标签，标签后接一个空格。不得使用小写标签、组合标签或表外标签。
- 描述使用英文，以动词开头，说明最终变化；建议整个标题不超过 72 个字符，末尾不加句号。
- 标题不包含姓名、分支名或 Agent 标识，不使用 `update code`、`some fixes` 等含糊描述。
- 按主要目的选模块：算子修复及其回归测试归 `OPERATOR`，单独补充测试归 `TEST`；
  为完善流水线而修改 CI 调用的脚本归 `CI`；跨模块架构重构归 `FRAMEWORK`。
- 不使用 `MISC`、`OTHER` 等兜底标签。扩展枚举时先更新本指南，不能在某个 PR 中临时自创标签。
- 未完成的 PR 使用 GitHub Draft 状态。内部 GitLab MR 的 `Draft:` 前缀单独处理，后面的标题仍遵循上述格式。
- PR 范围变化后同步更新标题和描述；分支名可以保留。

分支中的 `type` 表示变更类型，PR 标签表示主要影响的模块，两者分别选择：

| 分支 | PR 标题 |
|------|---------|
| `agent/refactor/frontend-layout` | `[FRAMEWORK] Isolate ONNX Runtime integration` |
| `<user_name>/fix/conv-padding` | `[OPERATOR] Fix asymmetric convolution padding` |
| `agent/ci/validate-mr-title` | `[CI] Validate merge request titles` |
| `agent/docs/contribution-guidelines` | `[DOCS] Add contribution guidelines and editor settings` |

## 代码风格与依赖边界

在编辑器中启用 EditorConfig 支持，基础设置由 [.editorconfig](../.editorconfig) 提供：

| 范围 | 规则 |
|------|------|
| 默认 | UTF-8、LF、文件末尾换行、清除行尾空格、4 空格缩进 |
| C/C++ | 4 空格、120 列，具体排版以 [.clang-format](../.clang-format) 为准 |
| Python、Shell | 4 空格缩进 |
| CMake | 2 空格，使用 cmake-format / cmake-lint 及 [.cmake-format.py](../.cmake-format.py) |
| YAML、JSON | 2 空格缩进 |
| Markdown | 不强制行宽，清除行尾空格，与现有 hook 保持一致 |
| `thirdparty/`、`src/paddle/` | 取消本仓库的 EditorConfig 属性覆盖，遵循上游约定 |

Markdown 需要显式换行时，可使用 `<br>`，不要依赖会被 hook 清除的行尾空格。
格式工具的版本及检查范围统一由 [.pre-commit-config.yaml](../.pre-commit-config.yaml) 定义。

- 主项目 C++ 使用 C++17，CINN 目标沿用现有的 C++20 要求；命名遵循所在模块，代码标识符使用英文。注释重点解释原因、约束和边界条件。
- 新代码放入职责对应的目录和命名空间，模块映射与边界见 [架构文档](architecture.md)。
- `src/frontend/onnxruntime/` 内直接使用 ORT 公开 API；共享引擎模块不得依赖 ORT SDK 或适配层头文件。
  独立 ORT 使用方按架构约定显式声明依赖。
- CMake 通过目标显式声明依赖，避免向全局注入 include 路径和编译选项。
- 引擎通用 STL 和 Abseil 头文件由 `src/utils/utils.h` 汇总；公共 SDK、独立 core、EPC runtime、
  kernel 等保持既有依赖边界，不为复用工具而引入整个引擎工具层。
- 公共类型、ABI、插件接口或包名的修改必须说明兼容性影响，涉及调用方调整时提供迁移说明。
- 第三方代码遵循上游风格，必要修改应说明原因，不进行无关的批量格式化。

## 验证要求

按改动的实际影响选择验证范围：

| 改动 | 验证要求 |
|------|----------|
| 文档、编辑器配置 | 检查链接、示例和配置效果，运行适用的提交前 hooks |
| 功能或缺陷修复 | 构建受影响目标，执行相关测试；适用时增加能复现问题的回归用例 |
| 公共 ABI、构建打包、共享执行路径 | 扩大到受影响的构建选项、平台和消费者验证 |
| K1/K3 特定实现 | 在对应硬件上验证，使用本次构建并部署的产物 |
| 性能优化 | 在相同模型、硬件、线程和构建条件下进行前后对比，说明正确性验证范围 |

- 明确测试目标、`--gtest_filter` 或模型用例筛选条件，不默认运行全量测试。
- 测试应验证改动的目的和关键边界，不重复已有用例或仅复述实现。需要全量验证时按目标、板卡或模型分片。
- 运行、数值和性能验证分别报告；仅运行成功不能表述为数值验证通过。
- 未执行、跳过和失败的项目均须明确说明，不以部分通过代替完整结论。
- 硬件测试前确认没有影响结果的无关负载。设备、部署和具体操作以
  [构建与硬件验证流程](../.agents/skills/build-verify/SKILL.md) 为准，不在贡献指南复制板卡信息。
- 没有可用设备时，明确写出未进行硬件验证。

算子开发参考 [算子开发指南](operator_development_guide.md)，整模型回归参考
[CI 测试指南](ci_test.md) 和 [modelzoo 管理指南](modelzoo_management.md)。
性能优化应采用可解释、可复用的规则，避免只针对某个模型的特殊分支。

## 文档与仓库内容

- 产品首页介绍使用和部署方式。开发指南和设计说明放在 `doc/`，从[文档索引](README.md)进入。
- 接口、配置、构建选项和行为变化，与描述它们的文档在同一个 PR 更新。
- ONNX 支持变更同步更新[后端支持表](supported_operators.md)。新增或修改 PIR schema 时同步更新 [PIR 算子定义](pir_op_def.md)。
- TileCompiler 设计更新在 [doc/tile_compiler](tile_compiler/README.md)，
  kernel 接口文档见 [doc/okf-helper](okf-helper/SKILL.md)。
- 不提交构建产物、临时报告或凭据。Agent 的计划、日志和中间产物放入忽略的 `.agents/workspace/`，不加入提交。
- 源码、脚本、测试和文档不得写入开发机相关的绝对路径；使用仓库相对路径、构建变量、环境变量或命令行参数。
  平台 ABI 路径及共享基础设施路径按 [AGENTS.md](../AGENTS.md) 的例外规则处理。

<a name="提交与-mr-检查"></a>

## 提交与 PR 检查

安装并使用统一的 pre-commit 流程，系统需提供 `shellcheck`：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install pre-commit
.venv/bin/python -m pre_commit install

# Stage only the files intended for this commit, then run the hooks.
.venv/bin/python -m pre_commit run
```

Agent 工作流检查由 pre-commit 独立安装解析依赖。直接运行时可使用
`python3 -m pip install PyYAML markdown-it-py`，然后执行
`python3 scripts/check_agent_harness.py`。运行[工作流定向回归](testing/agent_workflow.md)使用
`python3 -m unittest discover -s test/agent_workflow`，清理测试仅在隔离目录预览。

从已解决问题提炼可复用的机制、反例和验证方法时，请参考[工程经验库](experience/README.md)。
执行 `python3 scripts/check_agent_experience.py` 可验证知识包及索引。经验文稿须注明适用的来源和限制。

每次提交前：

1. 检查差异，只暂存本次提交需要的文件。
2. 对暂存改动执行 `pre-commit run`。
3. hook 修改文件后，检查修改、重新暂存并再次执行，直到所有适用的 hooks 通过。
4. 使用简洁英文提交消息描述实际变化，例如 `Add contribution guidelines and editor settings`。

PR 描述至少包含：

- **问题与变化**：解决的问题及最终行为，必要时给出修改前后的例子。
- **影响范围**：涉及模块、兼容性影响、迁移要求。
- **验证证据**：构建选项、测试命令或筛选条件、运行结果，硬件相关变更注明设备类型及配置。
- **未验证范围**：未执行、跳过、失败及剩余限制。

关键结论写入 PR 正文，不能仅引用本机路径或忽略目录中的日志。
合并前应通过适用的 CI 检查，并由至少一名维护者审阅。公开 CI 的实际检查范围以 [GitHub Actions 配置](../.github/workflows/build.yml) 与对应 commit 的运行结果为准；内部 GitLab 检查范围见 [.gitlab-ci.yml](../.gitlab-ci.yml)。
