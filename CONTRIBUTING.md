# Contributing to SpacemiT-EP

Thank you for contributing. This page describes the public GitHub workflow.
[详细中文贡献规范](doc/CONTRIBUTING.md) · [Code of Conduct](CODE_OF_CONDUCT.md) · [Security reporting](SECURITY.md)

## Get started

- For a reproducible bug or a feature proposal, open a [GitHub issue](https://github.com/spacemit-com/spacemit-ep/issues). Do not disclose vulnerabilities or sensitive material in public issues.
- Read the [development guide](doc/development.md) before modifying code. Public builds can initialize the pinned `thirdparty/spine-kernel` submodule alone; the optional MLIR backend and internal whole-model test lab have additional access requirements.
- Fork the repository, create a topic branch from current `main`, and open a pull request (PR) targeting `main`. Use a draft PR while work or verification is incomplete. Keep each PR focused on one task.
- Follow the [branch naming and PR title rules](doc/CONTRIBUTING.md). For example, `agent/fix/conv-padding` and `[OPERATOR] Fix asymmetric convolution padding`. Agent-assisted branches use the `agent/` prefix; other contributors use their lowercase GitHub username (existing internal naming conventions may continue).

## Before opening a PR

1. Review the relevant operator, configuration, ABI, or architecture documentation. Update the associated references when behavior changes.
2. Include regression tests that exercise the affected path. Run the relevant tests from the same build you intend to submit. Separate compilation, functional correctness, numerical comparison, and performance evidence.
3. Use the repository pre-commit hooks (see the [full contribution guide](doc/CONTRIBUTING.md#提交与-pr-检查)). Run `pre-commit run` on staged changes. Hardware-specific changes need target-device validation, or an explicit statement of what remains unverified.
4. Write a concise English commit message and PR title. In the PR description, state the problem, solution, impact or compatibility changes, tests and known limitations. Link an issue where applicable.
5. Follow the [public GitHub Actions workflow](.github/workflows/build.yml). Maintainers approve builds where required; the CI status for your commit is authoritative. Internal GitLab/NFS infrastructure is not a prerequisite for an external PR.

A successful build alone is not proof of correctness. Do not claim full coverage when tests were skipped, partially run, or executed only on a simulator. Keep artifacts, credentials, private paths and confidential information out of commits and public logs.

See the [detailed Chinese contribution guide](doc/CONTRIBUTING.md) for naming, code style, dependency boundaries, documentation requirements, and review conventions.
