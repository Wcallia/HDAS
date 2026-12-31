# 本轮学习基线训练完成记录

Flat-MAPPO 与 Adapted MADQN 各4种子均完成固定32,000环境时隙（含drain），总计256,000槽。正式训练无失败、无补跑；H-DAS U_s1–U_s4权重未改。最终测试正在执行，尚无本轮最终性能判定。

|模型|时隙|完整回合|更新数|训练循环秒|
|---|---|---|---|---|
|flat_s1|32000|126|160|1005.816|
|flat_s2|32000|117|160|1000.562|
|flat_s3|32000|126|160|1009.985|
|flat_s4|32000|113|160|1003.459|
|madqn_s1|32000|122|31745|322.922|
|madqn_s2|32000|123|31745|323.859|
|madqn_s3|32000|122|31745|326.296|
|madqn_s4|32000|124|31745|326.109|

正式训练驱动耗时2704.891秒；加保守预检收费240秒共2944.891秒，低于28800秒上限。原始启动、退出及命令见 runtime/events.jsonl。

每完整四回合块四格各一次；真实时隙分配和DAG子任务首次放置见 evidence/TRAINING_EXPOSURE_CHECK.json。回合均衡不意味着时隙均衡，预算尾部保留。

## 曲线与边界

![训练曲线](E:/project/504.74/HDAS_20261021/HDAS_20261021/code/c0_r1_p0_20261103/docs/grid_confirm_20261124/training_review/training_curves.png)

固定4k窗口，每条线一个seed；四格完整回合WSR等权。无收敛或最终性能改善声明；末两个8k窗口仍存在波动。下方两种损失的定义、尺度不同，不作跨算法大小比较。

完整逐窗口数据：[curves.csv](<E:/project/504.74/HDAS_20261021/HDAS_20261021/code/c0_r1_p0_20261103/docs/grid_confirm_20261124/training_review/curves.csv>)；[逐格8k窗口](<E:/project/504.74/HDAS_20261021/HDAS_20261021/code/c0_r1_p0_20261103/docs/grid_confirm_20261124/training_review/quarters.csv>)。

所有逐更新日志、回合记录、配置与检查点：[training](<E:/project/504.74/HDAS_20261021/HDAS_20261021/data/revision_runs_20261024/grid_confirm_20261124/training>)。

最终候选哈希见FINAL_FREEZE.json。独立评估全部完成后，交付进程才执行指标复算、完整性检查和报告生成。P14/P15/P16等历史判定及封存号段保持不变。
