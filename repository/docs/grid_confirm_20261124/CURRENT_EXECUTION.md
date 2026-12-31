# 当前运行入口（2026-11-24第二次技术恢复）

已执行恢复，不是待执行计划。保留所有旧runtime，不要以旧recovery_runtime/heartbeat.json判断新驱动状态。

- 当前驱动：resume_eval2.py；启动PID156468；日志resume2_runtime/driver_stderr.log。
- 独立看守：watch_resume2.py；启动PID33628。
- 等待完成并复算交付：finish_resume2.py；启动PID62388；日志delivery2_runtime。
- 当前心跳：resume2_runtime/heartbeat.jsonl（追加；读取最后完整JSON行）。
- 当前看守：resume2_runtime/watchdog.jsonl（追加）。
- 当前完成标记：resume2_runtime/result.json。失败可能只在stderr/attention，必须同时核对PID和心跳新鲜度。
- 最终交付标记：delivery2_runtime/COMPLETE.json或STOPPED.json；最终SHA见DELIVERY.json。

只读查看：

```powershell
D:/python/python.exe -X utf8 -B docs/grid_confirm_20261124/status.py
```

本次仅派发原来尚未启动的41个作业，15个完整结果复用，最后两个只补日志归档。
原模型、400个输入文件、185个冻结源码哈希通过；15个已完成作业共3000回合独立指标复算通过，
见evidence/SURVIVING_RESULTS_RECOMPUTE.json。全部56作业齐备后再进行最终统计和完整性判定。

恢复前累计保守计费10212.720秒（包括父进程退出后子进程执行上界）；恢复开始时尚余32987.280秒。
补归档和新执行持续累计；总上限43200秒、单作业7200秒，最多两路；不重置预算。
系统共享锁替换失败的隔离复现和追加写验收见evidence/RUNTIME_IO_CHECK.json。
完整补充协议见RESUME2.md。不要重复启动已有进程或重评完整作业。
