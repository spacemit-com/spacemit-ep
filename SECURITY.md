# SpacemiT-EP 安全问题报告 / Security policy

发现可能影响数据保密性、完整性或运行安全的问题时，请先私下报告。适用范围包括 ONNX 导入、Default 与 TileCompiler、扩展 kernel、EPC 编译和运行时、插件及 SDK、构建发布和设备验证工具。普通兼容性、功能和性能问题见[贡献指南](doc/CONTRIBUTING.md)。

## 如何报告

1. 打开 [GitHub Security](https://github.com/spacemit-com/spacemit-ep/security)。若该仓库提供 **Report a vulnerability**，使用此入口私下报告，而非创建公开 Issue；此说明不代表仓库已经启用该功能。
2. 若该入口未开启，或需要向特定人员披露，使用已知的、经确认的产品支持或维护者私下联系渠道。拥有内部 GitLab 权限的报告者也可使用 [Confidential Issue](https://docs.gitlab.com/user/project/issues/confidential_issues/)，先核对可见范围。若没有可靠的私下联系方式，可在公开 Issue 中仅询问安全报告渠道，**不要**披露漏洞本身、受影响的细节或复现材料。
3. 请勿在普通 Issue、公开 PR、代码评论、CI 日志或共享经验库中披露未修复问题的细节。保密 Issue 仍有多名可见成员，附件也要先脱敏。涉及第三方组件时由维护者协调上游处理。

## 报告中应包含什么

- **受影响范围**　版本或提交、平台与操作系统、后端、组件和必要的构建选项。无法确定版本范围时，列出已观察到的版本。
- **现象与影响**　触发前提、预期与实际行为、影响的数据或资源。区分已观察事实和待确认判断。
- **最小证据**　优先提供使用合成数据的最小复现说明、必要的 shape、dtype、布局和脱敏错误摘要。可附已验证的缓解办法。
- **后续联系**　保留可供维护者私下追问的渠道。无需在报告里粘贴真实凭据、用户数据、设备地址、生产权重、完整模型或内存转储。

## 发现敏感信息时

停止继续传播，私下告知负责人受影响的位置、版本和信息类别。请凭据管理者尽快撤销或轮换相关凭据，核查使用范围并协调处置副本。删除文件或修改当前版本不能使原凭据失效。不要在报告中重复原值，也不要自行改写共享 Git 历史。

## 维护者与自动评审

维护者在受限范围内核对报告和受影响版本，确定修复、回归验证和披露安排。修复与公告协调完成前保持必要的访问限制。是否回移到其他版本或分支，由维护者结合影响和实际发布情况决定。

Agent 与 OCR 遵循相同的披露边界。遇到敏感内容，公开反馈仅保留安全的位置提示和信息类别，必要细节转入保密渠道。先核对模型服务和输入的授权范围，不能把疑似泄露的 diff、历史评论或未脱敏的日志提交给未经授权的服务。离线检查方法见 [OCR 审查规则](doc/ocr_review.md)。

## English summary

Report suspected vulnerabilities privately. Open the repository's [Security tab](https://github.com/spacemit-com/spacemit-ep/security) and use **Report a vulnerability** if available. If it is unavailable, contact a maintainer through an already established private support channel. If no private channel is known, ask for one in a public issue without disclosing the vulnerability or its details.

Include the affected version or commit, platform, backend, impact, and a minimal reproducible example using synthetic, sanitized inputs. Do not include credentials, production data, private device addresses, or full memory dumps. Use regular issues for non-security compatibility problems.

Identify the affected release(s) from [GitHub Releases](https://github.com/spacemit-com/spacemit-ep/releases); if the range is not known, report the exact tested version or commit. This repository does not state a fixed support lifetime or promise backports for every version. Maintainers determine fixes and affected release branches after verification, and coordinate disclosure privately.
