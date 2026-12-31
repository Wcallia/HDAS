# P16 看守阶段截止逻辑修复与运行中作业故障场景 Windows 回归验收报告 (VERIFICATION_REPORT)

- **验收时间**：2026-11-18 (Asia/Shanghai)
- **代码提交基线**：基于 `79bb8b2` 追加看守阶段截止逻辑修复、消除假阳性假象并新增运行中作业卡死回归测试
- **验证原则**：
  1. 严格在同类 Windows 环境（Windows 10 Build 19045, win32）下的独立临时目录中进行；
  2. 仅运行模拟子进程（Mock Worker），绝不启动真实训练，绝不生成 24001–24020 开发回放，盲测集 21001–21020 与 23001–23020 保持物理封存；
  3. B1 唯一一次技术重启许可已在原运行中用尽，本轮执行完收尾与交付后彻底止步。

---

## 1. 原阶段超时假阳性根源剖析与看守阶段截止逻辑深度修复

### 1.1 原「阶段超时」假阳性根源分析
在上一版测试中，`phase_budget_timeout` 与 `teardown_delay_5s` 存在严重假阳性缺陷：
- **缺陷表现**：驱动在进入训练循环时执行了预判检查 `if train_end - time.perf_counter() < SEED_CAP: raise TimeoutError('insufficient remaining training budget for full seed cap')`。测试用例将阶段预算缩短至 1.2s~1.5s，而单作业种子上限设为 10.0s，导致驱动在**启动任何训练作业之前**就直接抛出异常退出；
- **误判原因**：测试用例断言 `assert ('phase' in str(reason) or 'budget' in str(reason))`，因异常信息中包含 `'budget'` 字符串而误判为通过，实际**根本没有覆盖运行中的作业**。

### 1.2 看守行为核心修复实现
按照看守职责分工与安全边界，对 `supervise.py` 进行深度工程修复：
1. **阶段截止主动强杀存活作业**：
   - 到原阶段截止时刻（`now >= phase_deadline`）时，即使驱动卡死未做处理，看守主动通过 `psutil` 扫描驱动生成的全部子进程树及 `status.json` 中记录的 active 作业；
   - 看守立即向仍在运行的作业发出终止信号（`proc.kill()`），先清理其孙进程再终止作业自身；
   - 看守等待并确认作业彻底退出（`proc.wait()`），精准记录发出终止时间 `kill_issued_monotonic` 与作业退出时间 `job_exit_monotonic`。
2. **收尾窗口边界与功能专一化**：
   - 确认作业全部退出后，才正式开启收尾窗口（`teardown_deadline_monotonic = job_exit_monotonic + TEARDOWN_CAP`）；
   - **收尾窗口只用于写最终状态**，严禁任何作业进程在此窗口继续消耗资源运行。
3. **驱动卡死看守接管最终落盘**：
   - 若驱动卡死或无法在收尾窗口内写入最终状态，收尾窗口超时后看守调用 Windows Job Object / `child.kill()` 强杀驱动；
   - 由看守接管将最终状态落盘至 `status.json` 与 `terminal_watchdog_stop.json`，完整记录 `status: "budget_stop"`、停止原因、看守终结标记以及清理结果（包含被看守终结的作业 PID 与退出码）。

---

## 2. 模拟子进程 12 大用例逐项验收结果

### 2.1 验证套件运行命令
```bash
python docs/p16_balanced/recovery/test_driver_fixes.py
```
*注：套件包含严格的前置断言、时间单调性断言与固定验收容差核验，任一用例不符合预期即刻抛出 AssertionError 并返回退出码 1。*

### 2.2 逐项回归指标汇总对账表

| 用例编号与名称 | 测试场景描述 | 退出码 | 驱动最终状态与停止原因 | 看守状态 | 关键断言与细节核查 | 子进程清理 | 验收结论 |
| :--- | :--- | :---: | :--- | :---: | :--- | :---: | :---: |
| **1. normal_exit** | 模拟全流程正常调度完赛 | **0** | `complete` | `complete` | 标准基准运行正常完赛 | **0 泄露** | **PASS** |
| **2. concurrent_io** | 高频并发读取 `status.json` | **0** | `complete` | `complete` | 锁争用自动重试并恢复 | **0 泄露** | **PASS** |
| **3. injected_single_failure** | 状态写入注入 1 次锁冲突 | **0** | `complete` | `complete` | 诊断日志落盘，重试成功 | **0 泄露** | **PASS** |
| **4. persistent_write_failure** | 状态写入持续不可用（>5次） | **2** | `None` (收尾保护) | `stopped` | 生成 `status_write_failure` 快照 | **0 泄露** | **PASS** |
| **5. heartbeat_timeout** | 驱动心跳停滞卡死 | **2** | `technical_stop` | `technical_stop` | Job Object 强制清理进程树 | **0 泄露** | **PASS** |
| **6. job_timeout** | 单作业超时（0.8s），阶段预算充足 | **2** | `budget_stop`<br/>`TimeoutError('job hard limit ...')` | `stopped` | **保留单作业超时机制，精准识别单作业超限** | **0 泄露** | **PASS** |
| **7. phase_budget_timeout** | **作业运行中遭遇阶段预算截止** | **2** | `budget_stop`<br/>`TimeoutError('phase hard limit')` | `stopped` | **真正覆盖运行中作业；驱动精准触发 phase hard limit 终止作业并持久化最终状态** | **0 泄露** | **PASS** |
| **8. teardown_delay_5s** | **作业运行中阶段超时，收尾延迟 5 秒** | **2** | `budget_stop`<br/>`TimeoutError('phase hard limit')` | `stopped` | **覆盖运行中作业；看守放行收尾窗口；驱动延迟 5 秒落盘；teardown 单列记录 >=4.8s** | **0 泄露** | **PASS** |
| **9. driver_hang_teardown** | **作业超时后驱动卡死在收尾阶段** | **2** | `budget_stop`<br/>`TimeoutError('driver exceeded bounded teardown window...')` | `budget_stop` | **看守在收尾期限后强杀驱动进程树；落盘备用记录 terminal_watchdog_stop.json** | **0 泄露** | **PASS** |
| **10. hung_driver_running_job_phase_deadline** | **【新增用例】作业运行中驱动卡死，看守在阶段截止强杀作业并接管落盘** | **2** | `budget_stop`<br/>`TimeoutError('driver exceeded bounded teardown window...')` | `budget_stop` | **前置断言严格通过（作业存活且驱动卡住）；看守主动杀作业；收尾窗口只用于写状态；看守接管落盘与清理结果；单调时钟容差严格达标** | **0 泄露** | **PASS** |
| **11. duplicate_launch_after_complete** | 在已完赛目录发起二次重复启动 | **2** | 原样保持 `complete` | 原样保持 `complete` | 拒绝原因输出至 stderr；原目录文件与 SHA256 100% 保持一致无改写；原 watchdog 绝未被修改 | **0 泄露** | **PASS** |
| **12. duplicate_launch_during_run** | 第一次运行活跃期间并发重复启动 | **2 (并发)<br/>0 (主)** | 主运行推进至 `complete` | 主运行推进至 `complete` | 并发启动被秒拒退出（码 2，写 stderr）；主作业未受丝毫干扰顺利完赛 | **0 泄露** | **PASS** |

---

## 3. 核心新增用例现场时钟与容差严密核验凭据

在测试用例 `hung_driver_running_job_phase_deadline` 中，运行前固定的验收容差如下（仅容纳轮询与系统调度延迟）：
- 轮询间隔：$\Delta t_{\text{poll}} = 0.05\,\text{s}$ (50ms)
- 看守发出终止调度容差：$\text{TOLERANCE\_POLL} = 0.25\,\text{s}$ (250ms)
- 作业退出确认容差：$\text{TOLERANCE\_EXIT} = 0.30\,\text{s}$ (300ms)
- 最终状态落盘容差：$\text{TOLERANCE\_PERSIST} = 0.50\,\text{s}$ (500ms)

### 同一单调时钟实测对账表
全量时间戳统一采用系统单调时钟 `time.perf_counter()` 记录：

| 关键事件 | 触发主体 | 记录单调时间戳 (s) | 相对前序事件间隔 (ms) | 固定验收容差门槛 (ms) | 容差核验结果 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. 作业启动 (`job_start`)** | 驱动派发模拟作业 | `1905186.5652` | 基准时刻 | - | **前置断言：作业在 OS 中启动** |
| **2. 驱动卡死 (`driver_hang`)** | 驱动在截止前挂起 | `1905186.5724` | $+7.2\,\text{ms}$ | 必须在阶段截止前 | **前置断言：驱动卡死时作业仍存活** |
| **3. 阶段截止 (`phase_deadline`)** | 预定预算上限到达 | `1905187.9408` | $+1368.4\,\text{ms}$ | 阶段总预算 1.5s | **前置断言：早于阶段截止** |
| **4. 发出终止 (`kill_issued`)** | 看守主动扫描并强杀 | `1905187.9464` | $+5.7\,\text{ms}$ | $\le 250.0\,\text{ms}$ | **PASS** (仅延迟 5.7ms 即发出终止) |
| **5. 实际退出 (`job_exit`)** | 看守确认作业彻底退出 | `1905188.0765` | $+130.1\,\text{ms}$ | $\le 300.0\,\text{ms}$ | **PASS** (130.1ms 内作业彻底退出) |
| **6. 最终状态落盘 (`persisted`)** | 看守杀卡死驱动接管落盘 | `1905191.1316` | $+3055.1\,\text{ms}$ | $\le 3000\,\text{ms} + 500\,\text{ms}$ | **PASS** (收尾窗口满 3s 后 55.1ms 落盘) |

### 清理结果落盘凭证
看守落盘的 [`terminal_watchdog_stop.json`](recovery/actual/terminal_watchdog_stop.json) 中完整记录清理结果：
```json
{
  "status": "budget_stop",
  "reason": "TimeoutError('driver exceeded bounded teardown window (3.0s) after phase deadline')",
  "terminated_by_watchdog": true,
  "cleanup": [
    {
      "name": "child_proc_130384",
      "pid": 130384,
      "exit_code": 15,
      "terminated_by_watchdog": true,
      "kill_issued_monotonic": 1905187.946444,
      "job_exit_monotonic": 1905188.0765391
    }
  ],
  "phase_deadline_monotonic": 1905187.9407804,
  "kill_issued_monotonic": 1905187.946444,
  "job_exit_monotonic": 1905188.0765391,
  "final_status_persisted_monotonic": 1905191.1316307
}
```

全量回归测试 JSON 凭证落盘于：[`docs/p16_balanced/recovery/test_verification_results.json`](test_verification_results.json)。

---

## 4. 纪律声明与交付即停

1. **重启许可状态**：B seed1 预注册规定的唯一一次技术重启许可已在首次恢复中耗尽；
2. **本轮严禁重启训练**：严禁启动任何形式的训练；
3. **本轮严禁生成开发回放**：严禁生成 24001–24020 开发回放数据；
4. **盲测集物理封存**：测试集 21001–21020 与 23001–23020 保持未生成、未打开的绝对物理封存状态；
5. **门槛与稿件状态**：P16 维持 `TECHNICAL_STOP / INCOMPLETE`，性能门槛维持 `NOT_ASSESSABLE`，论文稿件返修继续保持暂缓。工程收尾已全部闭环并正式停止。
