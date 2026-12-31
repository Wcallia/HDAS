# 输入生成规则与训练/验证分离（本轮）

## 1. 训练输入：在线生成 + 逐回合网格混合

训练不使用任何冻结轨迹（`--workflow_trace_dir` 为空）。每个回合按
`onpolicy/envs/my/train_scenario_mix.py::_apply_grid_on_reset` 采样一个单元：

| 单元 | dag_num_tasks | num_servers | deadline_slack | dag_ratio |
|---|---|---|---|---|
| `n8_M4` | 8 | 4 | 10 | 10 |
| `n20_M4` | 20 | 4 | 10 | 10 |
| `n8_M8` | 8 | 8 | 10 | 10 |
| `n20_M8` | 20 | 8 | 10 | 10 |

- **均衡方式**：`--train_grid_balanced`。把训练回合按 4 个一块分组，每块用
  `np.random.RandomState(seed + 980031 + block*9973).permutation(4)` 生成一个无放回排列，
  块内四单元各出现一次；块间顺序独立。随机源是**私有生成器**，不消耗全局
  task/channel/policy RNG。
- **M 的变化**：当采样单元与当前 `world.num_servers` 不同，`grid_interface.rebuild_servers`
  按 `make_world` 的同一规则重建边缘服务器列表（`np.linspace(2, 10, M)` GHz、id 1..M、
  同一 `MecServer` 类、`com_range` 相同、云 id 顺延），服务器位置随后由
  `reset_world` 的确定性布局分配。
- **DAG/到达**：仍由 `DAGGenerator(seed=train_seed)` 与到达 RNG 在线生成；
  `deadline_slack=10`、`dag_ratio=10` 固定，不引入 slack3/ratio20。
- **训练种子**：1、2、3、4。不同种子只改变模型初始化与训练 RNG，不改变四单元序列的
  均衡性质（每块仍是四单元各一次）。
- **实际曝光核对**：每个 run 目录的 `grid_mix.jsonl` 逐回合记录
  `{episode_idx, label, deadline_slack, dag_num_tasks, dag_ratio, num_servers, u}`；
  训练结束后用它核对 160 回合是否每单元 40 次。`RUN_PROTOCOL.json` 记录冻结 flags 与
  构建时断言到的有效配置（obs=17、action=10、num_servers=8、max_servers=8）。

## 2. 验证输入：冻结轨迹 28001–28040

在冻结（`9ea5f3f`）之后才生成，训练过程不读取：

```powershell
python tools/generate_workflow_traces.py --preset settingC \
  --seed_start 28001 --seed_end 28040 --deadline_slack 10 \
  --dag_num_tasks 8 --dag_ratio 10 --out_root docs\grid_20261121\traces\n8
python tools/generate_workflow_traces.py --preset settingC \
  --seed_start 28001 --seed_end 28040 --deadline_slack 10 \
  --dag_num_tasks 20 --dag_ratio 10 --out_root docs\grid_20261121\traces\n20
```

生成规则（`tools/generate_workflow_traces.py`，冻结哈希见 `SHA256SUMS.txt`）：

- 到达：`random.Random(test_seed + ARRIVAL_STREAM_OFFSET)`，slot 1..200，
  以 `p = dag_ratio/episode_length` 到达；
- DAG 内容：`DAGGenerator(seed=test_seed + DAG_STREAM_OFFSET, deadline_slack=10,
  reference_frequency=10 GHz)`，拓扑 `general`，节点数 8 或 20；
- 任务类型：`RandomState(test_seed + TASK_TYPE_STREAM_OFFSET)`；
- `preferred_agent_id` 元数据：`random.Random(test_seed + ASSIGN_STREAM_OFFSET)`；
- 写盘附 `manifest.json`（每个轨迹的 `content_sha256`）。

**同一批输入**：n8 轨迹同时用于 `n8_M4` 与 `n8_M8`；n20 轨迹同时用于 `n20_M4` 与
`n20_M8`。因此单元间、种子间、方法与基线间都按 `test_seed` 配对。

## 3. 分离性论证

| 检查 | 结论 |
|---|---|
| 训练是否加载 28001–28040 轨迹 | 否（训练 flags 无 `--workflow_trace_dir`；`run_train.py` 不设置） |
| 验证是否读取训练生成器状态 | 否（评估只装 `install_trace_replay`，到达/DAG 来自轨迹） |
| 区间是否曾被使用 | 是首次使用：既有轨迹目录最高 `27001–27040`（另有 `26001–26200`）；全盘检索 `28xxx/29xxx/30xxx` 无轨迹文件 |
| 是否按结果挑种子/挑回合 | 否：冻结后一次性生成 40 个输入，全部回合进入汇总，不删回合、不补值 |

## 4. 评估时的环境输入一致性

- H-DAS 四格：`--workflow_trace_dir <对应 n 的轨迹>`，`--num_servers {4,8}`，
  `--max_servers 8`，`--deadline_slack 10`，`--dag_ratio 10`，确定性 argmax。
- 基线（HEFT、Cloud-Greedy）：同一轨迹目录、同一 seed 区间、原生接口（无 padding），
  规则动作不依赖训练。
- `deadline_slack` 与 `dag_ratio` 在轨迹生成时已写死；评估 flags 中重复给出同值，
  仅用于保持环境侧字段一致。
