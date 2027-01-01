# 阶段 0 · 原 H-DAS 代码审查

审查基准为 `5e9e099a0b5fe28495a3c7274c400e8f3a1ad4f6`。新实现位于 `repository/onpolicy/end_edge`。旧环境、旧训练和历史结果由基准提交提供。

| 原组件 | 代码依据 | 本章处理 |
| --- | --- | --- |
| DAG 生成与状态 | `onpolicy/envs/my/dag_generator.py`、`dag_workflow.py` | 复用生成器的 pipeline、fork_join、general，以及 DAGWorkflow 的就绪、运行、完成和失败状态。端边环境管理外部到达、截止、源位置和结果账本。 |
| 派发 | `onpolicy/envs/my/core.py` 中的 idle_agents shuffle、`environment.py` 中的固定位置动作 | 通过统一掩码枚举就绪子任务与执行节点的组合，采样一个联合动作。 |
| EFT | `onpolicy/utils/eft_rule_placement.py`、`R_Actor._fixed_eft_prior_scores` | 复用最小预计完成时间及固定负分数规则。传输和执行估计从端边环境取得。 |
| DAGEncoder 和 GAT | `onpolicy/algorithms/utils/dag_encoder.py` | 复用原类，输入端边任务属性与 DAG 依赖。 |
| GRU | `onpolicy/algorithms/utils/rnn.py:RNNLayer` | 复用原类，输入调度事件的全局资源和工作流摘要。 |
| PPO 和 GAE | `onpolicy/algorithms/r_mappo/r_mappo.py:ppo_update`、`onpolicy/utils/shared_buffer.py:compute_returns` | 继承概率比、裁剪目标和 GAE 递推。联合动作的候选数随事件变化，使用逐事件合法候选及批内掩码。 |
| KL | 原 `r_mappo.py` 计算 `KL(EFT || policy)` | 新机制分别计算 `KL(policy || EFT)` 和独立交互中的 `KL(candidate || active)`。复用 `mean_kl_from_logits` 的数值实现。 |
| 资源协调 | `onpolicy/envs/my/execution_lifecycle.py`、`core.py` 中的投影完成时间 | 保留派发与执行分离、确定性资源占用和实际完成反馈。端边节点、传输和槽位由新协调器管理。 |

## 原 Actor 参数路径

- `base.*` 编码原观测。`attention.attention.*` 是注意力模块，可受配置控制。`dag_encoder.*`、`dag_gate.*`、`dag_transform.*` 对图嵌入做门控融合。`rnn.rnn.*` 与 `rnn.norm.*` 生成时序状态。
- P12 的分数为固定 `-λ × EFT` 加三条学习残差。原动作输出层 `act.action_out.linear.{weight,bias}` 接收融合后的时序状态。`p12_meta_head.{0,2}.{weight,bias}` 接收云卸载倾向、关键路径标记、计算密集标记与云负载。`heft_residual_head.{0,2}.{weight,bias}` 逐动作读取归一化的放置代价。三条学习残差的末层均从零开始。
- 其他可选参数包括 `mod_head.{0,2}.*`、`eft_head.{0,2}.*` 和 `soft_dag_head.{0,2}.*`。P11 使用放置代价残差。`R_Actor.forward` 和 `evaluate_actions` 共用分数变换。固定 EFT/P14 路径记录合法分数供训练使用。
- 端边重建残差输入。任务—节点特征包括预计计算时长与传输时长、请求驻留与截止余量、任务工作量、节点标称与估计服务能力、占用及节点类型。拼接复用的 DAG 和 GRU 编码。唯一在线 actor 参数是 `residual_head.0.{weight,bias}` 和 `residual_head.2.{weight,bias}`，另更新 `value_network.0.{weight,bias}` 和 `value_network.2.{weight,bias}`。每次候选训练核对活动权重哈希及被冻结的参数哈希。
- 可执行审查 `python -m onpolicy.end_edge.audit_actor --output OUTPUT/legacy_actor_parameters.json` 列出离散 Actor 各配置下的完整参数名及形状。原入口 `repository/requirements.txt` 引用的 `requirements_revision.txt` 在基准树缺失，新模块提供独立依赖清单。

## 正式运行前锁定的研究参数

任务书给出更新事件数、版本 KL 上限、有效按时完成率降幅、工况和敏感性水平。正式配置还需要新任务的截止时限倍率、奖励权重、决策与更新耗时预算、服务质量回退阈值与窗口。这些参数影响正式结果和策略进入活动版本的条件。工程冒烟的取值记录于 `smoke.json`。
