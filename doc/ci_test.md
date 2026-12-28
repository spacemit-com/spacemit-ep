# 整模型 CI 测试指南

本页同时记录公共 GitHub Actions 与面向维护者的整模型测试、板卡/NFS 和内部 GitLab 发布流程。外部贡献者无需内部设备、共享存储、Nexus 或 GitLab 凭据即可进行[公开本地构建及测试](development.md)；提交 PR 时请注明未验证的硬件或整模型用例。

本文说明如何运行 K1/K3 的模型正确性、性能测试，以及如何读取和恢复报告。
模型目录和用例维护见 [modelzoo 管理指南](modelzoo_management.md)，
配置字段及运行器开发说明见 [CI 运行器配置](testing/ci_runner.md)。

## 测试范围与入口

测试覆盖整模型推理、EP 内部多线程，以及同一 Session 的并发请求。
运行器使用 Python 3.12+ 标准库和系统 OpenSSH，通过显式 SSH 绑定连接设备，不依赖 Titan。

| 入口 | 用途 |
| --- | --- |
| `test/ci_test/ci_accuracy_test.py` | 使用模型和 golden 数据检查输出正确性 |
| `test/ci_test/ci_perf_test.py` | 采集推理延迟、吞吐量和工作集峰值 |
| `test/ci_test/common/report.py` | 从已有结果恢复报告，不连接设备、不重跑模型 |
| `test/ci_test/common/cleanup.py` | 清理已记录的 CI 工作目录并恢复报告，不重跑模型 |

命令均在仓库根目录执行，可用 `--help` 查看完整参数。算子单元测试、分类数据集的
top-1/top-5 评测不属于这套 CI；精度报告中的计数是 golden 数据集通过数。

## 准备运行输入

手动运行通过变量提供部署路径和设备地址；CI 模板提供共享环境的默认值，可通过 CI 变量覆盖。
case 文件只维护相对路径和测试配置。

| 变量 | 含义 |
| --- | --- |
| `SERVER_NFS_ROOT` | 主控侧共享根目录，使用绝对路径 |
| `BOARD_NFS_ROOT` | 板端挂载同一共享目录的根路径，使用绝对路径 |
| `MODELZOO_ROOT` | 主控侧 modelzoo 根目录，模型和 golden 数据统一放在其中 |
| `MODEL_CASES` | 主控侧 case 入口 JSON 文件路径 |
| `BOARD_WORK_ROOT` | 板端运行工作根目录，NFS 模式下必须位于 `BOARD_NFS_ROOT` 内 |
| `K1_SSH_HOST`、`K3_SSH_HOST` | OpenSSH 目的地址或主机别名，可包含用户名 |
| `ORT_PACKAGE` | 包含 `onnx_test_runner`、`onnxruntime_perf_test` 及库的 ORT 压缩包 |
| `SPINE_RUNTIME_PACKAGE` | 可选的 spine-runtime 压缩包，用于本次运行的独立库环境 |

共享目录内的约定关系可以这样设置；两个 NFS 根目录、设备和包路径须提前赋值：

```bash
MODELZOO_ROOT="${SERVER_NFS_ROOT:?Set the server NFS root}/modelzoo"
MODEL_CASES="${SERVER_NFS_ROOT}/spacemit-ai-testcases/ci_test_spacemit_ort_cases.json"
BOARD_WORK_ROOT="${BOARD_NFS_ROOT:?Set the board NFS root}/.agents/spacemit-ep-ci"
REPORT_ROOT=".agents/ci-test/runs/$(date -u +%Y%m%dT%H%M%SZ)-${RANDOM}"
```

主控和板端必须能通过上述映射访问相同文件。运行器会校验 NFS 标记文件、设备架构、
已知板型与目标平台的对应关系，以及可用核心数。包在独立运行目录内展开，
`LD_LIBRARY_PATH` 优先使用本次 runtime 和 ORT 库，不安装或覆盖板端系统库。
ORT 和 runtime 压缩包均须只有一个顶层目录。

SSH 默认使用密钥或 agent，也可传入 `--ssh-config`。密码方式从
`SPACEMIT_CI_SSH_PASSWORD` 环境变量读取，使用 SSH_ASKPASS 传递；不要把密码放进 case
文件或命令参数。`--password-env` 可指定其他密码变量名。

## 通过 NFS 运行

下面是 Bash 示例，同时绑定 K1/K3，分别选择一个分类模型的精度、性能配置。
每次运行使用新的 `REPORT_ROOT`。示例提供独立 runtime 包；不需要时删除
`--runtime-pkg` 参数即可。

```bash
COMMON_ARGS=(
  --cases "${MODEL_CASES:?Set the case entry JSON}"
  --device "k1=${K1_SSH_HOST:?Set the K1 SSH destination}"
  --device "k3=${K3_SSH_HOST:?Set the K3 SSH destination}"
  --nfs-map "${SERVER_NFS_ROOT}=${BOARD_NFS_ROOT}"
  --remote-work-root "${BOARD_WORK_ROOT}"
  --modelzoo-root "${MODELZOO_ROOT}"
  --execute-pkg "${ORT_PACKAGE:?Set the ORT archive}"
  --runtime-pkg "${SPINE_RUNTIME_PACKAGE:?Set the runtime archive}"
  --known-hosts .agents/ci-test/known_hosts
)

python3 test/ci_test/ci_accuracy_test.py "${COMMON_ARGS[@]}" \
  --case-filter 'resnet50_fp16__accuracy__*' \
  --output-dir "${REPORT_ROOT}/accuracy"

python3 test/ci_test/ci_perf_test.py "${COMMON_ARGS[@]}" \
  --case-filter 'resnet50_fp32__performance__*' \
  --output-dir "${REPORT_ROOT}/performance"
```

省略 `--target` 时，按配置顺序执行已选中的两个平台。只运行 K3 时增加
`--target k3`，并只提供 K3 的 `--device` 绑定即可。不要同时在同一板卡上运行多个
性能任务，以免相互干扰。

NFS 模式直接使用共享模型、golden 和工作目录，不上传模型。省略 `--nfs-map` 时，
运行器通过 scp 部署包和输入；也可通过 `--remote-modelzoo-root`、
`--remote-test-data-root` 使用已有远端输入。远端精度模式仍需主控的
`--modelzoo-root`，以校验 golden 目录中模型的 SHA-256。

精度用例优先读取 NPY 输入与参考输出。尚未迁移的用例继续读取 PB，精度 CI 要求每个输出有参考。
精度和性能默认共用主控的 `--modelzoo-root`：性能读取 case 的 `model_path`，
精度读取 `data_path`，再通过 NFS 映射转换为板端路径。
`ort_default` 性能用例默认生成输入。设置 `use_dataset_inputs: true` 时读取 ONNX 同目录中的
TensorProto 输入，独立上传模式会部署整个精度目录。可用 `input_shapes` 选择匹配的样本。
`--test-data-root` 仅用于兼容独立存放 golden 的手动运行，指定时覆盖精度数据根目录。
手动运行默认保留工作目录；添加 `--cleanup-work-dir` 后只删除本次运行目录，保留主控报告。

## 运行 EPC Tile 用例

省略 `--backend` 时仅运行 `ort_default`。选择 `--backend epc_tile` 后，精度和性能测试默认
从 ONNX 重新编译 bundle，即使已有预编译产物也会使用本次编译的结果。沿用上文的 `COMMON_ARGS`，
将 `EPC_CLI` 设为主控端的 `epc_cli` 路径后即可运行。

```bash
python3 test/ci_test/ci_perf_test.py "${COMMON_ARGS[@]}" \
  --backend epc_tile --epc-cli "${EPC_CLI}" \
  --output-dir "${REPORT_ROOT}/epc-tile-performance"
```

需要优先复用已有 bundle 时添加 `--no-rebuild-epc-tile`。产物缺失时仍需现场编译。
两种模式都不会覆盖 Modelzoo 中的 bundle。详见 [EPC bundle 选择规则](testing/ci_runner.md#epc-bundle-选择规则)。

## 用例选择、线程和跳过

同一模型 ID 下的 `accuracy`、`performance` 各为配置列表，每个列表项就是一个用例。
不会将 target、线程数、容差等字段做笛卡尔积展开。维护中的基础矩阵为：

| 平台 | 性能线程数 | 精度线程数 |
| --- | --- | --- |
| K1 | 1、4 | 4 |
| K3 | 1、4、8 | 8 |

`threads` 为 EP 内部线程数 T，`concurrency` 为同一 Session 的并发请求数 C，
`executors` 为 EP 执行器数 E。C 默认 1，E 默认 C，E 最大为 4，且 T × E 不能超过
设备可用核心数。ORT 自身的相关线程参数设为 1，避免与 EP 线程设置混淆。

精度的 `repeat` 在 C=1 时交给工具进行 Session 内重复；C>1 时，运行器启动 repeat
轮独立进程，因为工具的并发路径不执行内部重复。性能的 `samples` 是完整采样次数，
`mode=times` 使用 `iterations`，`mode=duration` 使用 `duration_seconds`。

用例键为 `model_id__suite__config_id`，例如 `resnet50_int8__accuracy__k3_t8`。

| 参数或字段 | 行为 |
| --- | --- |
| `--case-filter` | 大小写敏感 glob，匹配完整用例键；重复传入时取并集 |
| `--target` | 与 case-filter 的结果取交集，可重复传入 |
| `--tag` | 匹配配置的 `tags`；多个 tag 之间取并集，再与其他过滤条件取交集 |
| 模型级 `skip: true` | 跳过该模型全部配置，优先于配置级 `skip: false` |
| 配置级 `skip: true` | 只跳过该配置；用 `skip_reason` 说明原因 |

过滤排除项不算 SKIP。被选中的 SKIP 会进入报告，不检查模型文件或连接设备，但仍须
通过配置字段校验。零匹配会生成错误报告并返回 2。分片和全局配置先合并、校验，
不能用过滤器绕过重复模型 ID 或损坏的 JSON。

## 精度与性能判定

分类精度配置使用 `"cosine": 0.999, "rtol": 0, "atol": 0`，CI 将阈值传给本仓库的
`onnx_test_runner --cosine 0.999`。每个浮点输出满足逐元素容差或 cosine 达标即可通过；
分类配置把数值容差设为零，使非完全一致的输出按 cosine 判断，形状和类型仍须一致。
`cosine` 是可选数值字段，范围 `[-1, 1]`；省略时仅用数值容差，不按模型名称推断。
`rtol`、`atol` 始终要求有限非负数；旧的 paired `"nan"` 应迁移为显式 `cosine` 字段。

INT8 的宽容规则只在报告阶段生效：原始结果为 FAIL，全部失败 cosine 值都有限且
严格大于 0.99、低于本例配置阈值，摘要与日志完整一致，并且没有其他错误时，
汇总状态改为 WARN。等于或低于 0.99、未实现项、崩溃等异常退出、缺少证据等情况保留原结果。
FP16/FP32 不适用这条报告规则。
新 runner 每个失败数据集只记录首次不匹配，即使 `repeat > 1` 也只要求一条完整失败诊断；
诊断中的阈值须与配置一致。旧 `nan` 和日志格式仍可用于历史报告恢复，不用于新运行。

WARN 保留 `raw_status=FAIL`、原始信息、数据集计数、退出码及日志，并记录阈值、
最低失败相似度和诊断数量。不会修改 `onnx_test_runner`、执行参数或 `cases/*.json`，
也不计入 PASS。数据集计数可能仍为 `0 / N`，表示工具原始判定。

性能 PASS 表示成功完成测量，当前没有性能回退阈值。times 模式完成请求数须等于
iterations；崩溃、超时、不完整输出或工具记录的推理异常均不能作为有效性能结果。
延迟单位为 ms，吞吐量为 requests/s，工作集为 MiB；汇总取各完整采样的中位数，
工作集取采样峰值。

## 报告与故障隔离

| 产物 | 用途 |
| --- | --- |
| `run.json`、`plan.json` | 运行信息、配置来源摘要和已选中的用例计划 |
| `cases/*.json` | 每个用例独立持久化的原始状态及结果 |
| `logs/` | 板端命令的 stdout/stderr |
| `report.html` | 可离线打开的交互报告，支持搜索和平台/状态筛选 |
| `results.json` | 包含报告策略结果的完整汇总 |
| `metrics.csv`、`summary.md` | 指标导出和文本摘要 |
| `junit.xml` | GitLab/JUnit 结果集成 |

HTML 顶部显示完整运行的 PASS/WARN/FAIL/ERROR/SKIP 数量，筛选只影响下方表格。
正确性、性能分开展示；展开 FAIL/WARN/ERROR 可直接查看完整原始错误日志、配置及采样结果。
分享报告时保留整个输出目录，才能使用日志和其他格式的相对链接。

单例失败后继续其他可执行用例；设备失联或进程无法清理时，该板后续项为 ERROR，
其他板继续。各格式独立导出，某种格式失败仍尝试生成其余报告，并保留导出错误。
JUnit 没有原生 WARN 状态，通过属性及警告文本记录，不产生 failure 节点；
WARN 数量以汇总报告为准。

| 退出码 | 含义 |
| --- | --- |
| 0 | 仅 PASS/WARN/SKIP；有警告时汇总为 WARN，全跳过为 SKIPPED |
| 1 | 存在报告阶段仍为 FAIL 的模型用例 |
| 2 | 执行、配置、报告错误，或没有匹配用例 |
| 130 | 用户中断 |

整体结论优先级为 ERROR、FAIL、WARN；没有这些状态时为 PASS 或全跳过的 SKIPPED。
非空输出目录会被拒绝，避免混入历史结果。已有运行用恢复命令重新生成报告：

```bash
python3 test/ci_test/common/report.py \
  --output-dir "${REPORT_ROOT}/accuracy" --recover
```

恢复不重跑模型，未完成项标记 ERROR，已有 SKIP 和运行错误保留；报告策略会重新读取
原始证据，不能通过恢复把缺日志或已有导出错误的运行变成成功。

## GitHub Actions 单元测试流水线

[Build EP](../.github/workflows/build.yml) 在三平台 `build` 完成后（除 `main` 推送外，构建前需通过 `build-approval` 人工审批），
直接消费 `build` 产出的自包含单元测试包，在 **x86_64** 与 **K3 riscv64** 上执行 C++ 单元测试（不含 E2E 模型）：

- **`build` 阶段打包**：对 `x86_64` 与 `riscv64` 打开 `-DSPACEMIT_EP_BUILD_TESTS=ON`，通过
  [`scripts/package_unit_tests.sh`](../scripts/package_unit_tests.sh) 对 5 个 C++ 测试二进制与配套共享库
  （`libspacemit_core.so*`、`libonnxruntime.so*`、`libspert.so*`）做 `strip` 裁剪后，连同
  [`scripts/run_unit_tests.sh`](../scripts/run_unit_tests.sh)、`scripts/check_gtest_results.py` 与 `SHA256SUMS.txt`
  压缩为 `unit-tests-<platform>.tar.xz`（约 21–23 MiB）上传为 `unit-tests-<platform>` 制品（发布包矩阵仍单独关闭测试构建）。
- **`test-x86_64`（`ubuntu-24.04`）**：下载 `unit-tests-x86_64` 制品，校验 SHA-256 与动态库解析路径后运行
  对应分层的全部 5 个测试二进制，并以 `SPERT_BACKEND=spacemit-k1` 再跑同一分层。GTest JSON 结果归档为 `unit-test-results-x86_64`。
- **`test-k3`（`[self-hosted, linux, riscv64, spacemit-k3]`）**：零 JavaScript Action 依赖，先校验 `riscv64` 与
  SpacemiT K3 设备树，通过 GitHub REST API（`permissions: { actions: read }`，使用 `0600` 临时 `curl` 配置文件并按 1 MiB 并发 HTTP Range 分片拉取，签名 URL 到期前自动刷新，下载完成即清除配置文件与 `GH_TOKEN`）获取 `unit-tests-riscv64` 制品，校验 SHA-256 与全部 5 个二进制的 `ldd` 装载路径，随后在真机上执行对应分层测试并由 `check_gtest_results.py` 汇总结果。
- 仅 GitHub Release 发布事件（`release.published`）运行 `full`。PR、`main` 推送、手动和定期构建统一运行
  `fast`。手动触发时用 `clean_build` 控制是否绕过编译缓存，已移除 `test_tier` 输入。
  [发布工作流](../.github/workflows/release.yml)通过 `workflow_call` 调用同一提交的 Build EP。验证和打包并行，上传须等待验证成功。
- **公开仓库自托管 Runner 安全要求**：由于 `test-k3` 会在自托管 K3 硬件上执行 PR 编译产物，仓库设置
  **Settings → Actions → General → Fork pull request workflows** 必须开启
  **Require approval for all outside collaborators**，维护者在审批 `build-approval` 前应先审查 PR 改动（包含工作流、脚本与 C++ 测试代码）。

### 编译缓存

[build-ep](../.github/actions/build-ep/action.yml) 默认关闭 ccache。Build EP 的三个平台分别缓存编译结果，
每次仍会重新配置、链接、安装并检查 SDK。工作流不缓存构建目录、安装目录或测试包。

| 触发条件 | 测试分层 | 编译缓存 |
| --- | --- | --- |
| PR、普通手动构建 | fast | 恢复匹配的归档，不上传 |
| 推送到 main | fast | 恢复后在 SDK 检查通过时保存新归档 |
| 每周一北京时间 03:17、手动勾选 `clean_build` | fast | 不读取或写入，也不启用编译器 launcher |
| 发布 GitHub Release | full | 同上 |

仅 `main` 推送免 `build-approval` 审批，其余 Build EP 触发方式仍需人工审批。工具链压缩包沿用单独的 SHA-256 校验与缓存。
首次运行或缓存恢复失败时从源码构建，ccache 安装失败时回退到常规编译。

编译缓存按运行系统、架构、目标平台、测试开关、编译器、工具链、SDK 依赖和构建参数隔离。
完整键包含提交 SHA，未精确命中时按相同配置的前缀恢复最近归档。ccache 逐个检查源文件、头文件与编译命令。
每个平台的本地缓存上限合计为 768 MiB。x86_64 将其中 512 MiB 分给宿主 SDK，另外两份各 128 MiB
分给嵌套的 glibc 和 musl 设备 core。缓存构建关闭 C++20 模块扫描，避免对未使用模块的 CINN
引入 ccache 不支持的 GCC 参数。ISL 经 `ISL_COMPILER_LAUNCHER` 把同一个启动脚本传给 Autotools。

在构建作业的 Summary 中分别查看 `sdk`（其余目标）、`cinn`、`isl`、`glibc-core` 和 `musl-core`
（后两项仅 x86_64）的 `Cacheable calls`、`Hits`、`Misses` 和不可缓存原因。统计日志只覆盖本次构建。
验证复用时可在 main 成功保存归档后对同一提交手动触发普通构建，检查各组的编译次数与命中率，
再勾选 `clean_build` 对照。Actions 恢复归档成功只说明拿到了缓存文件。

## GitLab CI 接入

任务定义见 [ci-build-package-test.yml](../.gitlab/ci-build-package-test.yml)。
精度和性能任务各以 K1/K3 matrix 执行，同一 target 共用 `resource_group` 互斥。
ORT 包来自同次 `build-riscv64` 产物；测试失败后仍恢复报告并上传 artifacts，保留 7 天。
设备地址、共享路径及 NFS 映射的默认值集中在模板的 `.model-test-riscv64.variables` 中。

| CI 变量 | 配置 |
| --- | --- |
| `SPACEMIT_CI_CASES` | 入口 case JSON，可自动加载编号分片 |
| `SPACEMIT_CI_K1_DEVICE`、`SPACEMIT_CI_K3_DEVICE` | 两个平台的 SSH 目的地址，默认使用固定板卡 IP |
| `SPACEMIT_CI_SSH_USER` | 裸地址默认补上 `root`；地址已有 `user@` 时保持原值，留空则使用 SSH 配置的用户 |
| `SPACEMIT_CI_MODEL_ROOT` | 主控/server 的统一模型和 golden 根目录，不能填板端路径 |
| `SPACEMIT_CI_REMOTE_WORK_ROOT` | 板端工作根目录，默认包含 `CI_PIPELINE_ID` 和 `MODEL_TARGET` |
| `SPACEMIT_CI_NFS_MAP` | 默认配置主控共享根目录到板端挂载点的 `SERVER_ROOT=BOARD_ROOT` 映射；留空切换为 scp 部署 |
| `SPACEMIT_CI_RUNTIME_PKG` | 可选的 runtime 包路径 |
| `SPACEMIT_CI_SSH_CONFIG` | 可选的 OpenSSH 配置文件 |
| `SPACEMIT_CI_SSH_PASSWORD` | 可选的密码环境变量，使用 CI secret 管理 |
| `SPACEMIT_CI_CASE_FILTER` | 单个 glob，默认 `*`；CLI 可重复传入多个过滤器 |
| `ENABLE_UNIT_TEST` | 设置为 `1` 或 `true` 时启用 `test-riscv64`，在 A60 和 A100 QEMU 上运行 `spacemit_ep_test_backend_default` |
| `ENABLE_ACC_TEST` | 设置为 `1` 或 `true` 时启用 `test-accuracy-riscv64` 整模型精度测试 |
| `ENABLE_PERF_TEST` | 设置为 `1` 或 `true` 时启用 `test-performance-riscv64` 整模型性能测试 |

三个测试开关默认关闭，仅在 schedule/web pipeline 中按上述值启用；未设置、空值、
`0` 或 `false` 均不启用。发布构建规则会排除这三个测试任务，
`build-riscv64` 保持原有触发规则，不受测试开关控制。
模型测试结果目录为 `${LOG_DIR}/models-${MODEL_TARGET}-${MODEL_SUITE}`。

只运行整模型精度和性能测试时，可设置：

```text
ENABLE_UNIT_TEST=0
ENABLE_ACC_TEST=1
ENABLE_PERF_TEST=1
```

CI 不再需要单独的数据根目录变量。模型和 golden 均从 `SPACEMIT_CI_MODEL_ROOT`
按 case 内路径索引，板端路径由 `SPACEMIT_CI_NFS_MAP` 自动换算。
构建 ID 使用 `CI_PIPELINE_ID`，两个 suite 共用同一次构建产物，并按 target 串行使用工作根目录。

CI 默认开启工作目录清理：正常结束或用例失败后先在运行器内清理，`after_script`
根据 `run.json` 中预先记录的工作目录再尝试清理并恢复报告。清理时先终止未结束的远端进程，
通过 SSH 删除板端所有的私有 case 文件，再由主控删除自己展开的包，兼容 NFS root-squash。
只删除本次 run 的唯一子目录；工作根目录为空时才删除它，不递归删除其他 run 或 NFS 根目录。
HTML、JUnit、JSON 和原始日志位于主控输出目录，不参与清理。清理错误进入报告的运行错误，
正常执行路径返回失败；兜底重试成功也不抹掉已有错误。

运行前仍需准备以下条件：

- CI runner 能读到 case 入口、全部编号分片和 modelzoo，并能创建、删除共享工作目录；板端挂载同一共享目录。
- runner 使用 Python 3.12+ 和 OpenSSH；板端需要 Bash、setsid、tee、ps、awk 等运行器使用的系统工具。
- 用密钥、SSH agent 或 `SPACEMIT_CI_SSH_PASSWORD` secret 配置认证。密码不写入模板；使用 SSH 主机别名且在配置中指定用户时，将 `SPACEMIT_CI_SSH_USER` 留空。
- ORT 发布包不包含 `libspert.so`。板端系统必须有兼容的 spine-runtime，或通过 `SPACEMIT_CI_RUNTIME_PKG` 指定独立包供本次运行加载。
- 完整模型矩阵需要足够的 job 超时。Runner 应给 `after_script` 预留清理和出报告的时间；整机断电、强制终止或完全失联时，不能保证清理完成，残留目录须恢复连接后处理。

GitLab 不会仅因 `after_script` 返回非零而改变成功脚本的 job 状态，因此正常路径在运行器
结束前完成清理并返回相应退出码；`after_script` 用于中断后的兜底及报告恢复。
job 超时默认不执行 `after_script`，需根据完整矩阵耗时设置 `RUNNER_SCRIPT_TIMEOUT`、
`RUNNER_AFTER_SCRIPT_TIMEOUT` 和 job 总超时以预留收尾时间，见
[GitLab after_script 说明](https://docs.gitlab.com/ci/yaml/#after_script)。

## GitHub Actions 常规构建审批

[Build EP](../.github/workflows/build.yml) 在推送到 `main` 时自动启动构建，无需人工审批。审批任务跳过时，只要三平台构建成功且工作流未取消，两个单测任务都会运行。
面向 `main` 的 PR、手动、定期和 GitHub Release 触发的 Build EP 仍先等待一名仓库管理员批准。
管理员在运行页点击 **Review deployments**，选择 `build-approval`，再点击 **Approve and deploy**。一次批准即可启动三个平台的 SDK 构建。
[Pre-commit](../.github/workflows/pre-commit.yml) 独立运行，无需审批。

同一 PR 或 `main` 上的新提交会取消旧的等待或构建任务。每次手动运行单独审批，互不取消。
仓库管理员变更时，需在 **Settings → Environments → build-approval** 同步更新 **Required reviewers**。

## 手动发布 Linux 与 OpenHarmony 包

### GitHub Actions 构建发布包

[Build EP Release](../.github/workflows/release.yml) 有两个入口。用于构建的分支或 tag 需要包含该工作流。

- **仅构建**。工作流合入默认分支后，在 **Actions → Build EP Release → Run workflow** 选择分支，
  或通过 [REST API](https://docs.github.com/en/rest/actions/workflows#create-a-workflow-dispatch-event)
  指定分支或 tag。手动运行只生成 Actions 产物，即使指定了 tag 也不会修改 Release 或发布 Python 包。
- **构建并附加到 Release**。在 **Releases → Draft a new release** 选择或创建与 `VERSION_NUMBER` 完全相同的 tag（不加 `v`），在可变发布中保留附件区为空，
  点击 **Publish release**。[发布事件](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#release)
  会按该 tag 的提交构建。正式版和预发布版都支持。管理员批准 `build-approval` 后，同一运行对该 tag 和提交执行 `full` 单测。
  三个平台打包、Build EP 工作流、x86_64 和 K3 测试步骤均成功后，才将三个压缩包和三个校验文件附加到原 Release。跳过、失败或取消均不能放行。
  确认附件齐全后，将 Linux riscv64 的两个 wheel 发布到 SpacemiT GitLab PyPI。

通过 API 手动构建 `main` 时，使用具有 Actions 写权限的凭据执行以下命令。

```bash
gh api --method POST repos/spacemit-com/spacemit-ep/actions/workflows/release.yml/dispatches -f ref=main
```

每次运行都为 `x86_64`、`riscv64` 和 `riscv64.ohos` 构建包含 ONNX Runtime 的发布包。
在运行页的 **Artifacts** 下载对应平台的 `spacemit-ort.<平台>.<版本>`，解压后在同一目录执行
`sha256sum --check *.tar.gz.sha256` 校验压缩包。

每个归档均检查 SHA-256 和 `manifest.json` 中的 `arch`、`version`、`git_commit_id`。打包自定义 ORT 时，在 SDK 根目录提供对应的 `LICENSE` 和 `ThirdPartyNotices.txt`，或用 `ORT_NOTICES_DIR` 指定两者所在目录。仓库锁定的三个 SDK 未附带这两个文件，打包脚本按未裁剪的 ORT 库摘要匹配[同一源码版本的声明](../thirdparty/onnxruntime/README.md)。

上传中断时，在原运行中选择 **Re-run failed jobs**，复用相同的构建产物。不要清空附件。重新构建可能产生不同的字节和摘要。

- 上传前重新核对 tag 指向、原 Release ID 和发布状态，逐一比对已有文件名、上传状态和 GitHub 返回的 SHA-256。出现额外文件、摘要缺失或冲突时停止，保留现场供维护者核查。
- 仅补传缺失文件，上传后复查全部六项。[不可变发布](https://docs.github.com/en/code-security/concepts/supply-chain-security/immutable-releases)锁定后无法补传。即使提前附加了文件，本次构建的摘要也可能不同，不能依赖自动匹配。
- 若原产物已过期或需更换二进制，使用新版本和新 tag，保留旧版以便回退。

单独推送 tag、推送分支、提交 PR、保存草稿和编辑 Release 都不会触发打包。
常规 [Build EP](../.github/workflows/build.yml) 仍检查 SDK 构建。GitHub 工作流不创建 Release，也不上传 Nexus。

### 发布到 SpacemiT GitLab PyPI

首次发布前配置一次凭据。

1. 在 [GitLab 项目 33](https://git.spacemit.com/archive/pypi) 的 **Settings → Repository → Deploy tokens**
   创建带 `read_package_registry` 和 `write_package_registry` 权限的[项目部署令牌](https://docs.gitlab.com/user/project/deploy_tokens/)。
2. 在 GitHub 仓库的 **Settings → Environments → gitlab-pypi → Environment secrets** 中，
   将部署令牌的用户名存为 `GITLAB_PYPI_USERNAME`，令牌值存为 `GITLAB_PYPI_TOKEN`。
   该环境只允许 tag 部署，使用匹配 `*` 的版本号 tag，例如 `2.1.0-a4`。

发布任务从本次运行的 `spacemit-ort.riscv64.<版本>` 产物中提取 `onnxruntime-ep-spacemit` 和 `spacemit-epc`，
校验归档、平台、提交、包名和版本，使用 Twine 上传到
`https://git.spacemit.com/api/v4/projects/33/packages/pypi`。x86_64 和 OpenHarmony 的 wheel 只保留在各自的 SDK 内。
Python 版本号来自 `VERSION_NUMBER`，例如 `2.1.0-a4` 对应 `2.1.0a4`。

缺少凭据或上传失败时，已上传的 GitHub 附件会保留。两个包分别发布，修复后只重跑失败的发布任务。
每次发布前复核 tag 和 GitHub 全部附件摘要，再查询[项目 PyPI 索引](https://docs.gitlab.com/api/packages/pypi/)。只有同名 wheel 的项目下载链接和 SHA-256 完全匹配时才跳过上传。冲突、重定向或无法确认的已有文件会使任务失败。
要发布新的构建，请更新 `VERSION_NUMBER` 并使用新 tag。

### GitLab 构建与上传 Nexus

在 GitLab 的 Run pipeline 页面设置 `BUILD_COMMIT`，指定要发布的 Git 分支、tag 或完整
commit SHA。web pipeline 将运行 `release-riscv64-linux`、`release-riscv64-ohos` 与
`release-x86_64-linux`，先获取远端引用和 tag，再检出该版本并分别构建、打包；其中
`release-x86_64-linux` 同时配置 `RISCV_ROOT_PATH` 与 `RISCV_OHOS_ROOT_PATH`，在包内一并
产出 `x86_64`、`riscv64` 与 `riscv64_ohos` 三套 `ccpkg`。常规构建和模型测试任务不参与该发布流程。

需要上传 Nexus 时，通过 CI secret 或 Run pipeline 变量提供非空的 `NEXUS_USER`（格式为 `username:password`）。
三个发布任务会将本次生成的 `.tar.gz` 和对应 `.tar.gz.sha256` 分别上传到
`https://nexus.bianbu.xyz/repository/ai/spacemit-ep/`，保留原文件名；包名中分别含
`riscv64`、`riscv64.ohos`、`x86_64` 以区分平台。

未设置或留空 `NEXUS_USER` 时跳过上传；CI artifacts 仅保留 `build.log`（保留 7 天），不再保留发布压缩包。
提供 `NEXUS_USER` 后，缺失压缩包或校验文件、网络请求失败、HTTP 状态不是 200/201 都会使发布任务失败。

常见问题可先按以下顺序定位：零匹配检查完整用例键和过滤条件；精度预检失败检查
模型摘要、数据目录和 `config.txt`；ERROR 查看设备/进程日志；FAIL/WARN 展开原始比较日志。
