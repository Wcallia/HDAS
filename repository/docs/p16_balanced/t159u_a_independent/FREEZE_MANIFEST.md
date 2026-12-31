# 冻结清单（t159u）

- 时间（Asia/Shanghai）：2026-11-19 17:21:32
- 父提交：`78d9c3c569338d4373b4b5545736199d26ec883d`
- 写入时 HEAD：`78d9c3c569338d4373b4b5545736199d26ec883d`（冻结提交的 Git SHA 见随后的 `FREEZE_COMMIT.json`）
- 实验身份：看到开发结果后选择 A 臂的新独立验证，不是 P16 原预注册通过。B 臂 FAIL 与 P14/P15 历史判定不变。
- 作业：8 臂 x 4 场景 = 32，640 条回合记录。输入拟用 25001-25020；21001 与 23001 继续封存。
- A1-A4 正式 8k 已与 `training_integrity.json` 逐文件核对；未跟踪草稿中 A2-A4 错误哈希不采用，见 `HASH_ERRATA_UNTRACKED_DRAFT.md`。
- 基线最佳种子（开发口径 A 精确有理数，唯一确定）：Flat=`flat_s1`，MADQN=`madqn_s1`，已与 `BASELINE.json` 及磁盘哈希核对。
- 统计脚本合成测试：`python -B -u test_stats_synthetic.py`，11 tests OK。
- 完整机器可读记录：`FREEZE_MANIFEST.json`。
