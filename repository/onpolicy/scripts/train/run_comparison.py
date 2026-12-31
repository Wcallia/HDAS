#!/usr/bin/env python
"""
AMLAS vs AMLAS-HD 对比实验启动脚本
=============================================

实验组设计：
┌──────┬─────────────────────┬───────────┬──────────┬──────────┬────────┐
│ 组号 │ 名称                │ --use_dag │ GNN融合  │ DAG掩码  │ 云节点 │
├──────┼─────────────────────┼───────────┼──────────┼──────────┼────────┤
│  ①   │ AMLAS (baseline)    │   False   │    ✗     │    ✗     │   ✗    │
│  ②   │ AMLAS + Cloud       │   False   │    ✗     │    ✗     │   ✓    │
│  ③   │ AMLAS-HD (full)     │   True    │    ✓     │    ✓     │   ✓    │
│  ④   │ AMLAS-HD (no-GNN)   │   True    │    ✗     │    ✓     │   ✓    │
│  ⑤   │ AMLAS-HD (no-mask)  │   True    │    ✓     │    ✗     │   ✓    │
└──────┴─────────────────────┴───────────┴──────────┴──────────┴────────┘

用法:
    # 顺序运行所有实验 (默认)
    python run_comparison.py

    # 只运行指定实验组 (例如只跑实验①和③)
    python run_comparison.py --groups 1 3

    # 指定随机种子列表 (多种子实验)
    python run_comparison.py --seeds 1 42 123

    # 调整训练步数
    python run_comparison.py --num_env_steps 50000

    # 干跑（只打印命令，不执行）
    python run_comparison.py --dry_run
"""

import subprocess
import sys
import os
import argparse
import time
from pathlib import Path


# ────────────────── 实验组定义 ──────────────────
EXPERIMENT_GROUPS = {
    1: {
        "name":  "AMLAS_baseline",
        "desc":  "AMLAS (baseline): 纯边缘, 无DAG, 无云",
        "extra_args": [
            "--num_clouds", "0",
            # use_dag 默认 False, 无需额外设置
        ],
    },
    2: {
        "name":  "AMLAS_cloud",
        "desc":  "AMLAS + Cloud: 有云节点, 无DAG增强",
        "extra_args": [
            "--num_clouds", "1",
            # use_dag 默认 False
        ],
    },
    3: {
        "name":  "AMLAS_HD_full",
        "desc":  "AMLAS-HD (full): 完整版, 云+DAG+GNN+掩码",
        "extra_args": [
            "--num_clouds", "1",
            "--use_dag",
            # use_gnn_fusion 默认 True
            # use_dag_mask 默认 True
        ],
    },
    4: {
        "name":  "AMLAS_HD_noGNN",
        "desc":  "AMLAS-HD (no-GNN): 消融 - 去掉GNN编码器",
        "extra_args": [
            "--num_clouds", "1",
            "--use_dag",
            "--no_gnn_fusion",
            # use_dag_mask 默认 True
        ],
    },
    5: {
        "name":  "AMLAS_HD_noMask",
        "desc":  "AMLAS-HD (no-mask): 消融 - 去掉DAG感知掩码",
        "extra_args": [
            "--num_clouds", "1",
            "--use_dag",
            "--no_dag_mask",
            # use_gnn_fusion 默认 True
        ],
    },
}


def build_command(group_id: int, seed: int, common_args: dict) -> list:
    """构建单个实验的命令行参数"""
    group = EXPERIMENT_GROUPS[group_id]
    experiment_name = f"{group['name']}_seed{seed}"

    # 训练脚本路径
    train_script = str(Path(__file__).parent / "train_my.py")

    cmd = [
        sys.executable, train_script,
        "--algorithm_name", common_args["algorithm_name"],
        "--experiment_name", experiment_name,
        "--env_name", "MEC",
        "--scenario_name", "simple_spread",
        "--num_agents", str(common_args["num_agents"]),
        "--num_env_steps", str(common_args["num_env_steps"]),
        "--episode_length", str(common_args["episode_length"]),
        "--seed", str(seed),
        "--n_rollout_threads", str(common_args["n_rollout_threads"]),
        "--hidden_size", str(common_args["hidden_size"]),
    ]

    # WandB is disabled by default. Pass --use_wandb only for explicit opt-in.
    if common_args["use_wandb"]:
        cmd.append("--use_wandb")

    # 组特有参数
    cmd.extend(group["extra_args"])

    return cmd


def run_experiment(group_id: int, seed: int, common_args: dict, dry_run: bool = False):
    """运行单个实验"""
    group = EXPERIMENT_GROUPS[group_id]
    cmd = build_command(group_id, seed, common_args)

    print("\n" + "=" * 70)
    print(f"  实验组 {group_id}: {group['desc']}")
    print(f"  Seed: {seed}")
    print(f"  实验名: {group['name']}_seed{seed}")
    print(f"  命令: {' '.join(cmd)}")
    print("=" * 70)

    if dry_run:
        print("  [DRY RUN] 跳过执行")
        return True

    start_time = time.time()
    try:
        result = subprocess.run(cmd, check=True)
        elapsed = time.time() - start_time
        print(f"\n  ✓ 实验组 {group_id} (seed={seed}) 完成, 耗时 {elapsed:.1f}s")
        return True
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start_time
        print(f"\n  ✗ 实验组 {group_id} (seed={seed}) 失败 (退出码={e.returncode}), 耗时 {elapsed:.1f}s")
        return False
    except KeyboardInterrupt:
        print(f"\n  ⚠ 实验组 {group_id} (seed={seed}) 被用户中断")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="AMLAS vs AMLAS-HD 对比实验",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    # 实验选择
    parser.add_argument("--groups", type=int, nargs="+",
                        default=[1, 2, 3, 4, 5],
                        choices=[1, 2, 3, 4, 5],
                        help="要运行的实验组编号 (默认: 全部)")
    parser.add_argument("--seeds", type=int, nargs="+",
                        default=[1],
                        help="随机种子列表 (默认: [1])")

    # 公共训练参数
    parser.add_argument("--algorithm_name", type=str, default="mappo",
                        choices=["rmappo", "mappo"],
                        help="算法名称 (默认: mappo)")
    parser.add_argument("--num_agents", type=int, default=10,
                        help="智能体数量 (默认: 10)")
    parser.add_argument("--num_env_steps", type=int, default=8000,
                        help="训练步数 (默认: 8000, 正式实验建议 500000+)")
    parser.add_argument("--episode_length", type=int, default=200,
                        help="每回合长度 (默认: 200)")
    parser.add_argument("--n_rollout_threads", type=int, default=1,
                        help="并行环境数量 (默认: 1)")
    parser.add_argument("--hidden_size", type=int, default=64,
                        help="隐层维度 (默认: 64)")
    parser.add_argument("--use_wandb", action="store_true", default=False,
                        help="启用 wandb 日志 (默认: 关闭)")

    # 控制
    parser.add_argument("--dry_run", action="store_true",
                        help="只打印命令，不执行")

    args = parser.parse_args()

    common_args = {
        "algorithm_name": args.algorithm_name,
        "num_agents": args.num_agents,
        "num_env_steps": args.num_env_steps,
        "episode_length": args.episode_length,
        "n_rollout_threads": args.n_rollout_threads,
        "hidden_size": args.hidden_size,
        "use_wandb": args.use_wandb,
    }

    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║          AMLAS vs AMLAS-HD 对比实验                             ║")
    print("╠══════════════════════════════════════════════════════════════════╣")
    print(f"║  实验组: {args.groups}")
    print(f"║  Seeds:  {args.seeds}")
    print(f"║  算法:   {args.algorithm_name}")
    print(f"║  步数:   {args.num_env_steps}")
    print(f"║  Agent数: {args.num_agents}")
    print(f"║  wandb:  {'启用' if args.use_wandb else '关闭'}")
    print("╚══════════════════════════════════════════════════════════════════╝")

    total = len(args.groups) * len(args.seeds)
    completed = 0
    failed = 0

    for seed in args.seeds:
        for gid in args.groups:
            success = run_experiment(gid, seed, common_args, args.dry_run)
            if success:
                completed += 1
            else:
                failed += 1

    print("\n" + "=" * 70)
    print(f"  全部实验完成: {completed}/{total} 成功, {failed}/{total} 失败")
    print("=" * 70)


if __name__ == "__main__":
    main()
