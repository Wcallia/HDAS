# t161u 技术恢复记录（P16 A 臂独立验证）

本文件追加记录 2026-11-19（Asia/Shanghai）因缺失 `absl` 导致的技术中断及其恢复。
**不改写** 原冻结记录（`FREEZE_MANIFEST.json` / `FREEZE_MANIFEST.md` / `FREEZE_COMMIT.json` / `PROTOCOL.md`）
以及失败现场日志。本恢复**不改变**冻结的评估代码、模型、输入生成规则或统计方案。

实验身份不变：这是看到开发结果后选择 P16 A 臂开展的新独立验证，不是 P16 原预注册通过。
P16 B 臂 FAIL 及 P14/P15 历史判定不变。`21001–21020` 与 `23001–23020` 继续封存，本恢复不生成、不打开这些号段。

## 1. 核对冻结提交与失败现场

| 项目 | 值 |
|---|---|
| 分支 | `exp/p16-balanced-scenarios-20261117` |
| 工作区 HEAD | `1f467fa2a1f7342c7b7bd923435997e7c936e567`（记录冻结 SHA） |
| 冻结提交 | `e32230ff5af12298a7a3b96eef12f693115966ed`（2026-11-19 17:21:47 +08:00） |
| stash@{0} | 未改动（`On master: WIP H-DAS v2 softmask/credit before C0 acceptance`） |
| 失败命令 | `D:\python\python.exe -B -u docs/p16_balanced/t159u_a_independent/generate_traces.py` |
| 工作目录 | `E:\project\504.74\HDAS_20261021\HDAS_20261021\code\c0_r1_p0_20261103` |
| 退出码 | **1** |
| 错误 | `ModuleNotFoundError: No module named 'absl'`（`onpolicy/envs/__init__.py` 第 3 行 `from absl import flags`） |

失败现场（原样保留，不覆盖）：

`E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024\p16_a_independent_25001_20261119\`

| 文件 | 字节 | SHA256 | mtime (Asia/Shanghai) |
|---|---:|---|---|
| `logs/generate_C0.log` | 627 | `f36cb97071185c1144e8a1af75a69ed8154b339550df427b4bc49477f013c476` | 2026-11-19 17:22:09 +08:00 |
| `logs/generate_C0_FAIL.json` | 754 | `da6e373059b3ee24c6c7b1e1ef07e1231d163853a3e6e3e5cb7a919c4d10a57e` | 2026-11-19 17:22:09 +08:00 |

该目录当时仅有上述两个文件：`traces/`、`eval/`、`trace_hashes.json`、`eval_status.json` **均不存在**。
无可用的 25001–25020 输入，32 个评估作业均未启动。

冻结脚本与 `e32230f` 逐文件 SHA256 一致（`stats.py`、`common.py`、`generate_traces.py`、`run_eval_32.py`、`independent_recompute.py`、`PROTOCOL.md`、`FREEZE_MANIFEST.json` 等）。
A1–A4 与 `flat_s1` / `madqn_s1` 磁盘检查点哈希与冻结清单一致。

## 2. 原 P16 依赖来源（不是猜测最新版）

结论：`absl` 对应 PyPI 包 **`absl-py==2.5.1`**，安装在项目虚拟环境
`E:\project\504.74\HDAS_20261021\HDAS_20261021\.venv_hdas\Lib\site-packages`，
由 **pip** 安装（`absl_py-2.5.1.dist-info/INSTALLER` 内容为 `pip`；无 `direct_url.json`，标准 wheel，`Generator: hatchling 1.32.4`）。
解释器仍是 P16 实际使用的 `D:\python\python.exe`（Python 3.10.9）。

证据（原 P16 仓库内清单与入口，而非无关环境）：

1. 本仓库现行修订依赖 `requirements.txt` 仅引用 `requirements_revision.txt`。
2. `requirements_revision.txt` 明确钉死 `absl-py==2.5.1`，文件头注明：
   `Verified in .venv_hdas, Python 3.10.9 (2026-10-24).`
   同时钉死 `gym==0.26.2` 等现行修订包。
3. `.venv_hdas` 当前仍安装 `absl-py 2.5.1`，与上述钉死版本一致。
4. P16 实际入口 `docs/p16_balanced/worker.py` 在调用生成/训练/评估前注入：
   `sys.path[:0] = [ROOT/"tools", ROOT.parents[1]/".venv_hdas/Lib/site-packages", ROOT]`
   `run.py` 以 `sys.executable`（训练 manifest 记录为 `D:\python\python.exe`）启动 `worker.py`。
   这就是预注册所述「使用项目现有依赖路径」。
5. P16 训练 manifest（例如 `p16_balanced_20261117/train/A_s1/manifest.json`）记录解释器为 `D:\python\python.exe`。

未采用的清单：`requirements_legacy_20261023.txt` 与 `environment/requirements_legacy_frozen.txt` 中的 `absl-py==0.9.0` 属于修订前遗留冻结环境，不是现行 P16 修订运行依赖。
`environment/requirements_runtime.txt` 仅为 `absl-py>=2.0,<3` 的范围约束，版本不如 `requirements_revision.txt` 精确，故不作为安装依据。

## 3. 修复方式（最小变更，不改冻结代码）

**不向共享解释器 `D:\python\python.exe` 的 `site-packages` 安装任何包。**
原因：原 P16 从未把 `absl-py` 安装进 `D:\python`；它通过 `worker.py` 把 `.venv_hdas` 加入路径。
当前 `D:\python` 同样缺少 `gym`（修订钉死 `gym==0.26.2` 也在 `.venv_hdas`），若只补 `absl-py` 仍会在评估入口失败。
向共享环境装包会改变其他可能使用该解释器的进程，不符合「优先最小变更」。

恢复机制：新增本目录下的 `run_recovered.py`，在运行时：

- 复现 `worker.py` 的 `sys.path` / `PYTHONPATH` 注入（解释器仍为冻结的 `D:\python\python.exe`）；
- 同步设置 `KMP_DUPLICATE_LIB_OK=TRUE`、`P1_SKIP_ROLLOUT_DUMP=1`、`PYTHONDONTWRITEBYTECODE=1`，并清理与 worker 相同的诊断环境变量；
- **不编辑** 已冻结脚本，仅在导入后把各模块的 `OUT` 名称绑定到新目录，避免覆盖失败现场。

新运行目录（外部指定，不改冻结内容）：

`E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024\p16_a_independent_25001_20261119_t161u_recover1`

冻结的 `common.py` 将 `OUT` 硬编码为 `p16_a_independent_25001_20261119`，且无命令行/环境变量覆盖。
若修改冻结脚本以增加参数，将改变已冻结哈希，已被明确禁止。
因此采用「新恢复包装器 + 运行时重绑定 `OUT`」这一不改冻结文件的外部机制。

## 4. 环境对照（修复前后）

解释器始终为 `D:\python\python.exe`，Python 3.10.9。本恢复**未**对 `D:\python\Lib\site-packages` 执行 pip install / uninstall。

| 包 | `D:\python` 本机 site-packages（注入前） | 注入 `.venv_hdas` 后可见版本 |
|---|---|---|
| absl-py | 缺失 | 2.5.1（来自 `.venv_hdas`） |
| gym | 缺失 | 0.26.2（来自 `.venv_hdas`） |
| numpy | 1.26.4 | 1.26.4 |
| scipy | 1.15.3 | 1.15.3 |
| torch | 2.7.0+cu128 | 2.7.0+cu128 |
| networkx | 3.4.2 | 3.4.2 |
| PyYAML | 6.0.3 | 6.0.3 |
| pandas | 2.3.3 | 2.3.3 |
| matplotlib | 3.10.9 | 3.10.9 |

`absl` 模块文件：`E:\project\504.74\HDAS_20261021\HDAS_20261021\.venv_hdas\Lib\site-packages\absl\__init__.py`。

影响范围：仅当进程设置了上述 `PYTHONPATH` 时才能看到 `.venv_hdas` 中的包；未改变共享 `D:\python` 默认环境。无关项目（含 189.21）未触及。

## 5. 验收（不涉及任何盲测输入）

在设置 P16 路径后，使用 `import` 与 `--help` 检验生成与评估入口。
**未**使用 `25001–25020`、`21001–21020`、`23001–23020`，**未**生成轨迹，**未**启动 32 作业。

导入成功：`absl`、`absl.flags`、`gym`、`torch`、`numpy`、`onpolicy.envs.my.dag_generator`、`onpolicy.envs.my.workflow_trace`、`onpolicy.envs.my.MY_env`、`onpolicy.envs.my.environment`、`onpolicy.algorithms`。

`--help` 退出码均为 0：

| 入口 | 退出码 | 约耗时 |
|---|---:|---:|
| `tools/generate_workflow_traces.py --help` | 0 | 0.427 s |
| `tools/revision_experiment.py --help` | 0 | 2.397 s |
| `onpolicy/scripts/train/train_adapted_madqn_settingA.py --help` | 0 | 1.863 s |

日志与机器可读报告见本目录 `help_*.log`、`smoke_report.json`。

冻结哈希复核（恢复前）：A1–A4、`flat_s1`、`madqn_s1` 及全部冻结脚本相对 `e32230f` 未漂移。

## 6. 本恢复提交之后才能开始生成

本恢复文档与 `run_recovered.py` 提交后，才允许在新目录生成 `25001–25020` 四场景输入并运行原 32 作业。
判定规则仍完全沿用已冻结的 t159u 协议，不新增门槛，不根据结果挑种子或补跑。

恢复提交 Git SHA 将写在本段提交后的记录中（见同目录后续 `RECOVERY_COMMIT.json`，提交当时写入）。
