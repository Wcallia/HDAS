# t161u 第二次技术中断（32 作业启动失败）

判定：**NOT_ASSESSABLE**（技术中断，不是性能 FAIL）。已按授权立即停止，**未自动重试、未修改冻结脚本、未改门槛或模型**。

时间（Asia/Shanghai）：2026-11-19 18:13:00 +08:00

## 命令与退出

- 命令：D:\python\python.exe -B -u docs/p16_balanced/t159u_a_independent/t161u_recovery/run_recovered.py eval
- 工作目录：E:\project\504.74\HDAS_20261021\HDAS_20261021\code\c0_r1_p0_20261103
- 退出码：**1**
- 耗时：约 2.628 秒（未实际启动任何评估子进程）
- 完整日志（原样保留）：E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024\p16_a_independent_25001_20261119_t161u_recover1\logs\driver_eval.log
- SHA256：338c2cfbab68e03e14a0f251e628213c1106a2d8d218f2423d575e01ad037458（1489 字节）

## 错误

冻结脚本 
un_eval_32.py 第 49 行：

`
expected = load(src / "complete.json")["sha256"]
`

对 A 臂训练源 p16_balanced_20261117/train/A_s{1..4}/complete.json 取值时抛出 KeyError: 'sha256'。

实际 P16 complete.json 顶层键为：seconds、steps、meta_max_parameter_delta、checkpoint_sha256（四种子相同）。**没有** sha256 键。

补充（未在本次修复，仅记录）：checkpoint_sha256 含 32 个名字（包括 	raining_state.pt），而冻结脚本的 sha256_tree_pt(checkpoint_slots_8000) 只收集该槽位目录下 31 个 *.pt。即便改键名，直接相等比较仍可能失败。冻结清单 FREEZE_MANIFEST.json 使用的是 31 个槽位 *.pt 哈希。按授权，修复此问题需要改冻结评估代码，因此停止。

## 现场（原样保留，不删除、不覆盖）

新目录 .../p16_a_independent_25001_20261119_t161u_recover1：

- 四场景 25001–25020 轨迹与 	race_hashes.json 仍完整（SHA256 86570bf0608bdaa976bcce2e073598e7c2be316f1b192db565d619c7a9df96d5），输入核验此前已通过。
- 线程池先提交了 4 个 A_s1 作业；one_job 在读取 complete.json 之前已 mkdir 出空目录：val/A_s1_C0、val/A_s1_slack3、val/A_s1_ratio20、val/A_s1_stress（均为空）。
- 未写出 val_status.json 或 *_FAIL.json（异常为未捕获的 KeyError，不是评估子进程非零退出）。
- **0 / 32** 作业完成，无逐回合结果，未做统计判定。

原失败现场 .../p16_a_independent_25001_20261119/logs/generate_C0.log 与 generate_C0_FAIL.json 哈希未变。

## 日志末 30 行

见同目录 EVAL_INTERRUPT.json 的 	ail 字段，以及上述 driver_eval.log 全文。

## 未做事项

未修改 
un_eval_32.py 或其他冻结文件；未向 D:\python 安装软件包；未训练、未调参、未按结果挑选；未打开或生成 21001/23001；未改 B 臂 FAIL 或 tex。后续若要继续，需要在不偷偷改冻结哈希的前提下，另获授权处理该脚本与 complete.json 字段不一致的问题。
