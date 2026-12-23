# 整模型 CI 测试指南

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

## GitHub Actions 检查 K3 Runner

在 [Build EP](../.github/workflows/build.yml) 的 **Run workflow** 中选择已审核的分支，
勾选 `k3_smoke`。本次运行跳过 SDK 构建，仅在带有 `self-hosted`、`linux`、
`riscv64` 和 `spacemit-k3` 标签的 Runner 上检查架构与设备树。日志列出可用 CPU 数、
是否检测到 systemd 系统服务的 cgroup，以及过滤序列号等标识后的 `lscpu` 和
`cat /proc/cpuinfo` 输出。前台运行也可以通过检查。
任务不检出代码，不执行模型。普通 PR、主线推送和未勾选该选项的手动运行仍执行原有构建。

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

## 手动发布 Linux 与 OpenHarmony 包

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
