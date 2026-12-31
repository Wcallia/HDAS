# t159u：25001–25020 既往使用扫描报告

- **时间**：2026-11-19 Asia/Shanghai
- **仓库**：`E:\project\504.74\HDAS_20261021\HDAS_20261021\code\c0_r1_p0_20261103`
- **数据根**（非 repo/data）：`E:\project\504.74\HDAS_20261021\HDAS_20261021\data`
- **结论**：在已完成的可核验范围内，**未发现 25001–25020 曾作为训练、调参或评估输入号段被使用**，也未发现已生成的该号段轨迹目录。不把浮点/哈希/文件大小/日志行号巧合当作输入身份。

## 1. 前次 16:31 宽扫描（不重复启动）

- 脚本：`C:\Users\Administrator\t158u_audit25001.py`
- 日志：`C:\Users\Administrator\terminals\960548.txt`
- 开始：2026-11-19 16:31:31 Asia/Shanghai（UTC 08:31:31）
- 结束：2026-11-19 16:37:50 Asia/Shanghai，`exit_code=0`，耗时 378883 ms
- 模式：文件名与内容的**无词边界**子串 `2500[1-9]|2501[0-9]|25020`（会命中浮点与十六进制）
- 结果：`name_hits=0`；`scanned_files=102528`；`content_hit_files=25527`（需再分类）；`skipped_sealed_dirs=0`；`skipped_big>50MB=4`；`read_fail=0`
- 进程在本任务开始时已退出，**未再启动该命令**。

## 2. 体积与目录名清点（补充，不读权重字节）

- 文件约 163968，目录项约 8619
- 大于 50MB 的 5 个文件：4 个 jsonl（宽扫描按扩展名跳过了 4 个）+ 1 个 tiff（53.8MB，不在文本扩展名内）
  - `arch_v2/logit_probe.jsonl`（895,737,024 字节）
  - `p13_prior_scale_20261111/t146u_frozen_replay/_failed/...ts19001|19002|19003.../t146u_trace.jsonl`（三份）
  - `manuscript_data_mirror/scenario_overview/experimental_scenario_overview.tiff`
- 二进制类（`.pt`/`.npz`/`.zip`/`.gz` 等）约 60739 个、约 56.6 GiB：**不对权重或张量字节搜索数字巧合**。来源核验依靠路径名、`complete.json` / `manifest.json` / `SHA256SUMS` / `training_integrity.json` / `BASELINE.json` 中记录的哈希与本次逐文件复算。
- 目录名或文件名含 25001–25020：**0**。
- `frozen_traces` 与 P16 轨迹中无 `21001`、`23001`、`25001` 目录。未打开封存号段内容。

## 3. 身份导向扫描（完成宽扫描后的分类与大文件流式核验）

身份定义：JSON 字段 `test_seed` / `eval_seed_base` / `seed_start` / `seed_end` / `eval_seed` / `replay_seed` / `seed_base` 的整数值属于 25001–25020；或作为独立十进制整数出现、且不是浮点小数、十六进制哈希、文件大小或日志行号。

第一次身份扫描（16:58:51–17:08:36 Asia/Shanghai）走完 `scanned=102961`，但把证据写到 `C:\Users\Administrator\t159u_scan\SCAN_EVIDENCE.json` 时遇到 `PermissionError`（exit 1）。**扫描本身已完成**；为落盘证据，将输出改到本仓库 `docs/p16_balanced/t159u_a_independent/evidence/` 后重跑同一脚本（不是 16:31 无边界扫描）。第二次：17:10:06 起，`D:\python\python.exe`，日志 `C:\Users\Administrator\terminals\960550.txt`，exit 0，约 570 s。

第二次汇总：

- `scanned=102974`（略增是因为本目录新建了协议文件）
- `jsonl=69197`
- `skipped_bin=60977`（未对 `.pt`/`.npz` 等做内容搜索）
- `skipped_sealed=0`（不存在 21001/23001 轨迹目录）
- `read_fail=0`，`name_hits=0`
- 原始“身份文件”102 个，再分类如下。

### 3.1 大文件流式结果

- `logit_probe.jsonl`：3,139,367 行；字段命中 **0**；分词命中 11840，全部为 logit/bias 浮点（如 `0.25005`、`-2.25009`、`1.25018`），不是输入身份。
- 三份 `t146u_trace.jsonl`（失败重放，种子 19001–19003）：身份命中 **0**。
- tiff：仅文件名核验，不含 25001–25020。

### 3.2 对 102 个候选的误报排除

- **0** 条记录满足 `test_seed`/`eval_seed_base`/`seed_start`/`seed_end` 等字段值为 25001–25020。
- 本任务新建协议/脚本及未跟踪草稿（`P16_A_BLIND_PROTOCOL.md` 与 `blind_*.py`，以及 `docs/p16_balanced/t159u_a_independent/**`）：规划或勘误文本中出现该号段，**磁盘上没有对应轨迹，也未曾用于训练/评估**。未跟踪草稿保留，不作为冻结标准。
- 历史数据中的命中经预览核验均为：
  - 浮点工作负载，例如 `settingC_14001-14020/test_seed_14001.json` 与同源 P10 记录中的 `"compute_workload": 3920367708.25018`（评估种子实为 **14001**）；
  - 文件大小，例如 `seed_search_inventory.jsonl` 中 `"bytes": 25017`；
  - 事件日志行号，例如 `terminal_event_audit.csv` 末列 `event_line` 为 25019/25018/25002/25010，同行 `test_seed` 为 12018 等已用号段；
  - 十六进制哈希子串。

账本（P14/P15/P16 及恢复账本）无 25001 登记。PowerShell 历史无该号段（此前已查）。跟踪文件 `git grep -w` 在冻结文件加入前对 25001–25020 为 0。

## 4. 二进制来源如何核验（不靠权重数字）

- A1–A4 正式 8k：路径来自已跟踪 `training_integrity.json`，31 个 `.pt` SHA-256 与磁盘一致。
- Flat s1 / MADQN s1：路径与哈希来自已跟踪 `BASELINE.json`，已与磁盘及 `manifest.json` 哈希一致。
- 生成器输入身份以 `test_seed_<N>.json`、目录名 `settingC_<start>-<end>`、`manifest.json` 的 `seed_start`/`seed_end`、以及评估 `eval_seed_base` / `summary.episodes.test_seed` 为准。

## 5. 限制

- 不能仅凭“文件夹不存在”断言从未使用；本报告结合账本、结构化字段、生成/评估日志与清单、目录名，以及对文本/jsonl 的身份规则扫描。
- 未对约 56.6 GiB 权重做数字搜索（按协议，权重中的 25001 巧合不是输入身份）。
- 写到 `C:\Users\Administrator\t159u_scan` 曾被拒绝，证据改写入本仓库 `evidence/`；未改用其他办法读取 `E:\project\...` 受阻路径。
- 本扫描完成后、冻结提交前，本目录中的协议文件会提到 25001；这不等于号段已被训练或评估使用。

## 6. 判定

扫描充分完成。未见 25001–25020 作为输入号段的既往使用。可进入冻结提交；冻结提交之前不得生成该号段轨迹。
