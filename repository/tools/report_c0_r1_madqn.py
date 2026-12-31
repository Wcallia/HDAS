"""Recompute all prescribed results and verify saved replay evidence."""
import csv
import argparse
import importlib.metadata
import json
import math
from pathlib import Path
import statistics
import sys
from c0_r1_madqn import ROOT, OLD_DATA, CHECKPOINTS, TRACE, dump, read_json, sha
import numpy as np

OUT = OLD_DATA/'c0_r1/madqn_20261102'


def rows(path):
    return [json.loads(l) for l in Path(path).read_text(encoding='utf-8').splitlines() if l.strip()]


def write_csv(path, records):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)


def external(r):
    return dict(create_time=r['create_time'],deadline_relative=r['deadline_relative'],
        edges=r['edges'],tasks={t:{k:v for k,v in d.items() if k in
        ('compute_workload','input_size','output_size','predecessors')} for t,d in r['tasks'].items()})


def main():
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=OUT)
    OUT=parser.parse_args().output.resolve()
    orchestration=read_json(OUT/'orchestration_complete.json')
    assert not orchestration['failures']
    protected=read_json(OUT/'protected_files_before.json')
    changed=[p for p,h in protected.items() if sha(p)!=h]
    assert not changed, changed
    dump(OUT/'protected_files_after.json',dict(checked=len(protected),changed=changed))
    ref_dir=OLD_DATA/'fairness_protocol/c0_freeze/runs/cloud_greedy/evaluation_c0freeze_ep20_10041_60'
    ref_summary=read_json(ref_dir/'summary.json')
    ref_records={(r['test_seed'],r['workflow_id']):external(r) for r in rows(ref_dir/'workflows.jsonl')}
    ref_exo={e['test_seed']:e['exo_trail_sha256'] for e in ref_summary['episodes']}
    all_checkpoints,all_episodes,training,best,audits=[],[],[],[],[]
    ref_cfg=read_json(OLD_DATA/'c0_r1/runs/flat_s1/manifest.json')['config']
    resource_keys=('cloud_freq','cloud_max_concurrency','cloud_backhaul_mbps','cloud_latency',
        'deadline_slack','episode_length','num_agents','num_servers','num_clouds','task_input_size',
        'edge_freq_min','edge_freq_max','robot_freq_min','robot_freq_max','fix_cloud_load_obs',
        'fix_edge_queue','assign_before_decision','cloud_requires_edge_uplink','dag_ratio','dag_type','dag_num_tasks')
    for seed in (1,2,3):
        run=OUT/'runs'/f'madqn_s{seed}'
        manifest=read_json(run/'manifest.json')
        complete=read_json(run/'complete.json')
        assert all(manifest['config'][k]==ref_cfg[k] for k in resource_keys)
        assert manifest['config']['gamma']==manifest['madqn_config']['gamma']==1.
        assert not manifest['config']['workflow_trace_dir']
        assert complete['env_slots']==24000 and complete['q_updates']==23745
        transitions=rows(run/'transitions.jsonl')
        q_updates=rows(run/'q_updates.jsonl')
        episode_logs=rows(run/'episodes.jsonl')
        assert len(transitions)==24000 and len(q_updates)==23745
        assert all(math.isfinite(v) for r in q_updates for v in r.values())
        terminal_count=0
        late_count=0
        previous=None
        for slots in CHECKPOINTS:
            with np.load(run/f'replay_transitions_to_{slots}.npz') as archive:
                # Materialize once: NpzFile indexing decompresses an array on
                # every access and is prohibitively slow inside a row loop.
                data={k:archive[k] for k in archive.files}
                assert len(data['obs'])==4000 and data['obs'].shape[1:]==(10,13)
                for i in range(4000):
                    record=transitions[slots-4000+i]
                    assert int(data['env_step'][i])==record['env_step']
                    assert np.array_equal(data['actions'][i],record['actions'])
                    assert np.array_equal(data['rewards'][i],record['reward_agents'])
                    assert np.all(data['rewards'][i]==record['reward_team'])
                    assert np.all(data['dones'][i]==record['done'])
                    assert np.all(data['truncated'][i]==record['truncated'])
                    assert not (record['done'] and record['truncated'])
                    assert np.all(data['available_actions'][i,np.arange(10),data['actions'][i]]>0)
                    assert len(record['post_repair'])==10 and all(0<=a<6 for a in record['post_repair'])
                    assert abs(record['reward_team']-sum(c['credit'] for c in record['issued']))<1e-7
                    assert record['slot']>=200 or not record['issued']
                    assert record['truncated']==(record['env_step']==24000 and not record['done'])
                    if previous is not None and not previous['done']:
                        assert np.array_equal(previous['next_obs'],data['obs'][i])
                        assert np.array_equal(previous['next_available_actions'],data['available_actions'][i])
                        assert record['episode']==previous['episode'] and record['slot']==previous['slot']+1
                    previous=dict(done=record['done'],episode=record['episode'],slot=record['slot'],
                        next_obs=data['next_obs'][i],next_available_actions=data['next_available_actions'][i])
                    terminal_count+=int(record['done'])
                    late_count+=int(record['slot']>200 and record['reward_team']>0)
                    if record['slot']==200 and record['done']:
                        cohort=read_json(run/'cohorts'/f"episode_{record['episode']:04d}.json")
                        assert cohort['complete'] and all(w['completed'] or w['status']=='failed' for w in cohort['workflows'])
        assert terminal_count==complete['complete_episodes']
        assert sum(e['admitted'] for e in episode_logs)==complete['admitted_workflows']
        for e in episode_logs:
            actual=[r for r in transitions if r['episode']==e['episode']]
            assert abs(sum(r['reward_team'] for r in actual)-e['replay_reward_sum_once'])<1e-8
            if e['complete']:
                assert abs(e['team_return']-e['wsr'])<1e-8
                assert abs(e['replay_reward_sum_once']-e['wsr'])<1e-5
            cohort=read_json(run/'cohorts'/f"episode_{e['episode']:04d}.json")
            assert all(w['create_time']<=10.+1e-8 for w in cohort['workflows'])
            workflow_by_id={w['workflow_id']:w for w in cohort['workflows']}
            credited={}
            for tr in actual:
                for credit in tr['issued']:
                    wid=credit['workflow_id']
                    assert wid not in credited and workflow_by_id[wid]['success']
                    assert abs(credit['credit']-1/cohort['N'])<1e-12
                    credited[wid]=credit['credit']
            if e['complete']:
                assert set(credited)=={w['workflow_id'] for w in cohort['workflows'] if w['success']}
                assert actual[-1]['done'] and actual[-1]['slot']>=200
                assert all(w['completed'] or w['status']=='failed' or
                           w['deadline_absolute']<e['slots']*.05 for w in cohort['workflows'])
            assert [d for tr in actual for d in tr['subtask_decisions']]==cohort['decisions']
        training.append(dict(seed=seed,**complete))
        audits.append(dict(seed=seed,joint_replay_transitions_checked=24000,q_updates_checked=len(q_updates),
            completed_episode_identities_checked=terminal_count,positive_post200_transitions=late_count,
            unique_workflow_credit_verified=True,continuing_next_observation_verified=True,
            actual_decision_log_verified=True,
            resource_parameters_match_flat=True,development_trace_used_for_training=False,
            budget_tail=transitions[-1]))
        seed_rows=[]
        for slots in CHECKPOINTS:
            ckpt=run/'checkpoints'/f'slots_{slots}'
            ed=ckpt/'evaluation_c0_dev_10041_10060'
            summary=read_json(ed/'summary.json')
            records=rows(ed/'workflows.jsonl')
            assert {(r['test_seed'],r['workflow_id']):external(r) for r in records}==ref_records
            assert len(records)==190
            assert len(summary['episodes'])==20
            assert {e['test_seed']:e['exo_trail_sha256'] for e in summary['episodes']}==ref_exo
            completed=[r for r in records if r['completed']]
            successes=sum(r['success'] for r in records)
            assert successes==summary['successful']
            assert abs(100*successes/190-summary['WSR'])<1e-9
            assert abs(statistics.mean(r['makespan'] for r in completed)-summary['AMS'])<1e-8
            assert abs(statistics.mean(r['cdc_kb'] for r in completed)-summary['CDC'])<1e-8
            assert sha(ckpt/'models/madqn.pt')==read_json(ckpt/'checkpoint.json')['checkpoint_sha256']
            assert sha(ckpt/'models/madqn.pt')==read_json(ed/'evaluation_manifest.json')['checkpoint_sha256']
            decisions=[r for p in sorted(ed.glob('decisions_seed*.jsonl')) for r in rows(p)]
            prop=sum(r['proposed']>=5 for r in decisions)/len(decisions)
            executed=sum(r['exec_device']=='cloud' for r in decisions)/len(decisions)
            episode_wsr=[]
            for episode in summary['episodes']:
                wr=[r for r in records if r['test_seed']==episode['test_seed']]
                rate=100*sum(r['success'] for r in wr)/len(wr)
                assert abs(rate-episode['WSR'])<1e-8
                episode_wsr.append(rate)
                dec=rows(ed/f"decisions_seed{episode['test_seed']}.jsonl")
                all_episodes.append(dict(training_seed=seed,slots=slots,**episode,
                    cloud_proposed_frac=sum(r['proposed']>=5 for r in dec)/len(dec),
                    cloud_executed_frac=sum(r['exec_device']=='cloud' for r in dec)/len(dec),n_decisions=len(dec)))
            row=dict(seed=seed,slots=slots,WSR_ep_mean=statistics.mean(episode_wsr),
                WSR_ep_std=statistics.stdev(episode_wsr),WSR_pooled=summary['WSR'],
                AMS=summary['AMS'],CDC=summary['CDC'],cloud_proposed_frac=prop,
                cloud_executed_frac=executed,n_decisions=len(decisions),successful=successes,
                admitted=190,completed=len(completed),q_updates=read_json(ckpt/'checkpoint.json')['q_updates'],
                checkpoint_sha256=sha(ckpt/'models/madqn.pt'),evaluation_dir=str(ed))
            seed_rows.append(row); all_checkpoints.append(row)
        best.append(max(seed_rows,key=lambda r:(r['WSR_ep_mean'],-r['slots'])))
    aggregate=[]
    for slots in CHECKPOINTS:
        selected=[r for r in all_checkpoints if r['slots']==slots]
        r=dict(slots=slots,n_independent_training_seeds=3)
        for metric in ('WSR_ep_mean','WSR_pooled','AMS','CDC','cloud_proposed_frac','cloud_executed_frac'):
            r[metric+'_mean']=statistics.mean(x[metric] for x in selected)
            r[metric+'_seed_sd']=statistics.stdev(x[metric] for x in selected)
        aggregate.append(r)
    with (OLD_DATA/'c0_r1/multiseed/tables/checkpoint_eval_all.csv').open(encoding='utf-8-sig',newline='') as f:
        references=list(csv.DictReader(f))
    comparisons=[]
    for method in ('hdas','flat'):
        rr=[r for r in references if r['method']==method and int(r['slots'])==24000]
        assert len(rr)==3
        comparisons.append(dict(method=method,source='existing C0-R1 multiseed, not rerun',n_train=3,
            WSR_ep_mean=statistics.mean(float(r['WSR_ep_mean']) for r in rr),
            WSR_seed_sd=statistics.stdev(float(r['WSR_ep_mean']) for r in rr),
            WSR_pooled_mean=statistics.mean(float(r['WSR_summary']) for r in rr)))
    final=aggregate[-1]
    comparisons.append(dict(method='MADQN',source='this run; final 24k',n_train=3,
        WSR_ep_mean=final['WSR_ep_mean_mean'],WSR_seed_sd=final['WSR_ep_mean_seed_sd'],
        WSR_pooled_mean=final['WSR_pooled_mean']))
    for name in ('heft','cloud_greedy'):
        r=read_json(OLD_DATA/f'c0_r1/multiseed/reference/{name}_summary.json')
        comparisons.append(dict(method=name,source='existing C0 reference, not rerun',n_train=0,
            WSR_ep_mean=statistics.mean(e['WSR'] for e in r['episodes']),
            WSR_seed_sd=None,WSR_pooled_mean=r['WSR']))
    write_csv(OUT/'tables/checkpoint_results.csv',all_checkpoints)
    write_csv(OUT/'tables/episode_results.csv',all_episodes)
    write_csv(OUT/'tables/checkpoint_seed_summary.csv',aggregate)
    write_csv(OUT/'tables/training_budgets.csv',training)
    write_csv(OUT/'tables/exploratory_dev_best.csv',best)
    write_csv(OUT/'tables/final24k_comparison.csv',comparisons)
    dump(OUT/'audit.json',dict(PASS=True,seed_audits=audits,evaluations_verified=18,
        workflow_evaluations_verified=3420,episode_evaluations=360,exogenous_pairing=True,
        protected_files_unchanged=len(protected),seed_replacements=0,excluded_runs=0,
        developmental_only=True,final_test_used=False))
    dump(OUT/'statistics.json',dict(final24k=final,curves=aggregate,development_best=best,
        comparison= comparisons,independent_unit='training seed; n=3',
        standard_deviation='sample standard deviation, ddof=1',tests='none; descriptive development comparison',
        python=sys.version,packages={p:importlib.metadata.version(p) for p in ('numpy','torch','gym','networkx')}))
    report=[
        '# Adapted MADQN 接入 C0-R1：三种子开发阶段报告',
        '', '日期：2026-11-02。仅为开发阶段证据，未使用最终测试集。', '',
        '## 1. 已完成的工作', '',
        '按 de8cef3 的 C0-R1 定义接入 Adapted MADQN；从头训练固定种子1、2、3，每种子恰好24000个环境时隙（含排空），并保存、评价4k/8k/12k/16k/20k/24k共18个检查点。三个预定种子均保留，没有因排名改奖励、换种子或重跑替代。',
        '', '工作分支：`exp/c0-r1-madqn-20261102`，独立worktree：`code/c0_r1_madqn_20261102`。训练代码版本见 `formal_source_commit.txt`，报告工具的最终提交另见 `code_version.txt`。基于414c4e0，其C0-R1核心与de8cef3一致。C0环境、Q网络、DQN trainer、原评价器均未修改；仅增加独立训练/验收/编排/汇总和复现工具。',
        '', '## 2. 训练语义与N的确定方式', '',
        '- N不是回合开局预知。严格复用de8cef3：第200槽锁定已接纳工作流数N；此前成功先暂存，第200槽按1/N发放；其后新成功即时发放。没有预生成并泄露未来任务。N只供奖励归一化使用，未进入13维观察；修改N而保持世界状态不变时观察逐元素不变的检查已通过。',
        '- 每个按期成功只支付一次1/N，其他结果0。无接纳的回合用max(N,1)防除零、团队回报0。团队回报只计一次；每条联合经验给10个agent广播同一标量，各自DQN计算独立TD目标，loss再对agent平均。不能把十份奖励相加作为团队回报。',
        '- 使用gamma=1。Q目标为 r_i + (1-done)*max_a Q_target_i(next_obs,a)，只对可用动作取最大；真实终止不bootstrap。单纯到达第200槽或4k等检查点边界不产生done，非终止转移继续bootstrap；若第200槽恰好已全部终结，则属于真实终止。没有PPO、GAE或value decomposition。',
        '- 到达在200槽后停止，排空到活跃工作流结束或已接纳工作流最大deadline边界。末尾24000预算若切在回合内部，最后转移done=0、truncated=1，保留真实next_obs并bootstrap；不额外超预算排空，不把这个不完整回合当完整WSR样本。',
        '- 手动reset避免向经验回放写入新回合的初始观察作为上一回合终态。重置前恢复公共生成函数，防止R1包装器层层嵌套；不改生成器或环境物理规则。',
        '', '## 3. 开训前验收', '',
        '- 三个完整验收cohort均验证200槽后成功奖励进入真实JointReplayBuffer；累计团队奖励=WSR，float32奖励流误差小于3e-8。第200槽时仍活跃的cohort未终止、未截断。',
        '- 对真实MADQN.compute_loss构造Q_target最大值2、奖励0.25：非终止目标2.25、真终止0.25、预算截断2.25。',
        '- 1000槽在线pilot实际做745次Q更新，保存并逐条核对奖励/终止/动作字段；末尾截断的语义正确。pilot不属于正式三种子成绩，没有把其参数用于正式初始化。',
        '- 旧seed1检查点普通C0回归：20回合summary、190条工作流记录及20条逐回合动作序列与旧结果完全一致。旧合并WSR=27.368421%，AMS=4.896493s，CDC=3623.164215KB。旧文件未被写入。',
        '', '证据：`acceptance/ACCEPTANCE.json`、`acceptance/replay_*.npz`、`PREFLIGHT.json`、`pilot_online_1000/`、`legacy_regression/`。',
        '', '## 4. 实际训练预算', '',
        '| seed | 时隙 | 累计接纳工作流 | 完整回合 | 末尾不完整回合 | Q更新 | 训练秒数 |',
        '|---|---:|---:|---:|---|---:|---:|']
    for r in training:
        report.append(f"| {r['seed']} | {r['env_slots']} | {r['admitted_workflows']} | {r['complete_episodes']} | {r['partial_final_episode']} | {r['q_updates']} | {r['seconds']:.1f} |")
    report += ['', '每个种子24,000条联合转移，相当于240,000条agent转移；两者不可混称。回放容量10,000，预热256，batch=64，之后每槽一次更新，实际23,745次；target网络每200次Q更新同步，正式训练期同步118次，另有初始同步。原MLP为13→128→128→6，Adam lr=1e-3，其余DQN结构/规则沿用原实现。',
        '', 'epsilon从1.0线性降到0.05（24,000槽跨度）；最后一次动作使用约0.0500396。每4000槽的值依次约0.841667、0.683333、0.525000、0.366667、0.208333、0.050000。明确设置动作探索和经验采样随机流，以便复现。CPU单线程/进程，三个种子并行；与既有GPU PPO耗时不构成同硬件效率对照。',
        '', f"本次三种子并行训练及18次开发评测总墙钟为{orchestration['seconds']:.1f}秒（{orchestration['seconds']/60:.2f}分钟），不包含此前验收和事后汇总。",
        '', '训练使用在线生成工作流，workflow_trace_dir为空；开发回放仅用于无优化器更新的检查点评价。保存了每条转移、每次更新、每个完整/不完整cohort及六个检查点。完整回合的奖励恒等式均再次从磁盘经验复核。',
        '', '## 5. 六个检查点：主口径episode平均WSR（%）', '',
        '| 时隙 | seed1 | seed2 | seed3 | 三种子均值±样本SD |', '|---|---:|---:|---:|---:|']
    for r in aggregate:
        v=[x['WSR_ep_mean'] for x in all_checkpoints if x['slots']==r['slots']]
        report.append(f"| {r['slots']} | {v[0]:.2f} | {v[1]:.2f} | {v[2]:.2f} | {r['WSR_ep_mean_mean']:.2f} ± {r['WSR_ep_mean_seed_sd']:.2f} |")
    report += ['', '## 6. 预定主结果：最终24k', '',
        '| seed | episode平均WSR (%) | 20回合间SD | 合并WSR (%) | 成功/接纳 | AMS (s) | CDC (KB) | 云选择比例 | 云执行比例 |',
        '|---|---:|---:|---:|---|---:|---:|---:|---:|']
    for r in all_checkpoints:
        if r['slots']==24000:
            report.append(f"| {r['seed']} | {r['WSR_ep_mean']:.2f} | {r['WSR_ep_std']:.2f} | {r['WSR_pooled']:.2f} | {r['successful']}/190 | {r['AMS']:.3f} | {r['CDC']:.2f} | {100*r['cloud_proposed_frac']:.2f}% | {100*r['cloud_executed_frac']:.2f}% |")
    report += ['', f"MADQN最终主口径 **{final['WSR_ep_mean_mean']:.2f}±{final['WSR_ep_mean_seed_sd']:.2f}%**；合并比例的种子均值为{final['WSR_pooled_mean']:.2f}±{final['WSR_pooled_seed_sd']:.2f}%。AMS种子均值{final['AMS_mean']:.3f}±{final['AMS_seed_sd']:.3f}s；CDC {final['CDC_mean']:.2f}±{final['CDC_seed_sd']:.2f}KB。", '',
        'AMS/CDC完全沿用普通C0口径：对已完成工作流求均值，包含late完成，不含未完成和失败；因此是条件均值，必须与WSR和完成数一起解释。CDC仍是原C0的placement-based估算，未改成另一版环境的实测链路字节。云比例按首次子任务placement decision计数，排除idle/hold重复计数；proposed为请求，exec_device为环境修复后的执行目标，不能把所有agent-step动作频率替代该口径。',
        '', '## 7. 同一开发回放的既有方法参照', '',
        '| 方法 | episode平均WSR (%) | 训练种子SD | 合并WSR种子均值 (%) | 来源 |',
        '|---|---:|---:|---:|---|']
    for r in comparisons:
        sd='—（规则无训练种子）' if r['WSR_seed_sd'] is None else f"{r['WSR_seed_sd']:.2f}"
        report.append(f"| {r['method']} | {r['WSR_ep_mean']:.2f} | {sd} | {r['WSR_pooled_mean']:.2f} | {r['source']} |")
    h=next(r for r in comparisons if r['method']=='hdas')['WSR_ep_mean']
    f=next(r for r in comparisons if r['method']=='flat')['WSR_ep_mean']
    report += ['', f"描述性差值：MADQN减H-DAS为{final['WSR_ep_mean_mean']-h:+.2f}个百分点；MADQN减Flat为{final['WSR_ep_mean_mean']-f:+.2f}个百分点。该差值只描述本次开发回放与训练预算，不代表架构普遍优劣。", '',
        '本轮确认的是训练路径符合已冻结协议，以及该配置下MADQN的开发成绩较低；不能据此断言奖励稀疏、独立Q学习的协作困难或优化参数是已证实的原因。这些机制尚未做控制实验。本轮不按排名追加调参或替换三个预定运行。', '',
        '既有H-DAS/Flat采用120次PPO更新，本轮MADQN采用23,745次DQN minibatch更新，更新单位和样本复用机制不同。不能把同24k交互预算描述为相同梯度/计算预算。H-DAS/Flat已有报告中的workflows_seen_approx是单回合最大N，不是累计接纳数；本轮报告的是实际累计数，二者不能直接比较。',
        '', '## 8. 探索性开发集最好检查点', '',
        '| seed | 入选时隙 | episode平均WSR (%) | 合并WSR (%) |', '|---|---:|---:|---:|']
    for r in best:
        report.append(f"| {r['seed']} | {r['slots']} | {r['WSR_ep_mean']:.2f} | {r['WSR_pooled']:.2f} |")
    report += ['', '选择规则开训前固定：六个检查点中episode平均WSR最高，并列取较早检查点。此表有开发集选择偏差，只作探索性补充，不能取代最终24k主结果。',
        '', '## 9. 证据与统计边界', '',
        '- 独立训练重复n=3，全部保留；每检查点20个固定开发episode是重复测试，不是20次独立训练。三个种子×20回合不能冒充60个独立训练样本。',
        '- 三种子SD与每个种子内episode SD分别给出。主WSR为逐episode等权平均，合并成功/接纳数比例另列；不能混用二者。',
        '- 本轮不做显著性宣称、不根据均值差与SD大小判断显著性。六检查点开发搜索的最好分数不用于无偏效应估计；无结果排除、无种子替换。',
        '- 18次评价的任务内容和外生过程哈希均与同一Cloud-Greedy开发回放匹配。评测只做确定性masked Q argmax，检查点哈希前后不变。',
        '- C0自身模型近似及跨节点通信等历史限制仍存在；本轮没有将之前另一版physical_clock环境改动混入C0。结论仅限指定C0-R1开发阶段。',
        '', '## 10. 复现与交付', '',
        '工作目录为独立worktree；Python为 `../../.venv_hdas/Scripts/python.exe`。完整实际argv/cwd见 `commands.jsonl`，逐调用退出码和耗时见 `status/`，标准输出及错误见 `logs/`。以下输出目录必须使用新名称，不覆盖本次数据。',
        '', '完整从验收到汇总的可执行复现脚本：`tools/reproduce_c0_r1_madqn.ps1 -OutputRoot <新的绝对目录>`；它先检查目录不存在，依次进行短程验收、旧检查点回归、pilot、三种子训练与18次评测、汇总。此脚本交付供复现，本次没有另行重跑三种子。',
        '', '```powershell',
        '../../.venv_hdas/Scripts/python.exe tools/check_c0_r1_madqn.py --output <new_acceptance_dir>',
        '../../.venv_hdas/Scripts/python.exe tools/c0_r1_madqn.py train --seed 1 --steps 1000 --pilot --output <new_pilot_dir> --device cpu',
        '../../.venv_hdas/Scripts/python.exe tools/c0_r1_madqn.py train --seed 1 --steps 24000 --output <new_seed1_dir> --device cpu',
        '# seeds 2、3仅更换 --seed 与独立输出目录；检查点是 <run>/checkpoints/slots_{4000..24000}',
        '../../.venv_hdas/Scripts/python.exe tools/c0_r1_madqn.py evaluate --output <checkpoint_dir> --device cpu',
        '../../.venv_hdas/Scripts/python.exe tools/report_c0_r1_madqn.py --output <experiment_root>',
        '```', '',
        '- `tables/checkpoint_results.csv`：18行逐种子/检查点主指标、合并WSR、AMS/CDC、云比例、检查点哈希和原始目录。',
        '- `tables/episode_results.csv`：360行逐episode结果与终结分类；`checkpoint_seed_summary.csv`为每时点种子汇总；`training_budgets.csv`为真实预算。',
        '- `runs/madqn_s{1,2,3}/replay_transitions_to_*.npz`：全部72,000条联合转移，包含obs、next_obs、mask、action、reward、done、truncated及episode/slot索引；`transitions.jsonl`额外记录奖励发放、实际修复动作和子任务执行日志。',
        '- `cohorts/episode_*.json`：每个训练cohort的工作流、奖励事件、分配和执行决策；`q_updates.jsonl`记录每次Q更新。',
        '- `checkpoints/slots_*/models/madqn.pt`：冻结推理模型；`training_state.pt`存网络、target、optimizer和RNG。未序列化环境内部状态，不能声称中途可精确断点续跑；从头复现由命令、代码版本和种子定义。',
        '- `audit.json`：磁盘记录复算与恒等式检查；`protected_files_before/after.json`：旧证据保护；`PREFLIGHT.json`：运行前固定方案；`formal_source_commit.txt`、`code_changes.diff`：代码版本。',
        '', '## 11. 后续统一验证安排', '',
        '本轮至此结束开发对照。下一轮再为H-DAS、Flat、MADQN统一预先冻结检查点选择规则、独立验证回放和最终测试流程。必须在查看独立验证结果前决定使用最终24k还是开发集选择策略，并将方法选择与最终测试分开；本轮没有打开或运行最终测试集。', '']
    (OUT/'C0_R1_MADQN_MULTI_SEED_REPORT.md').write_text('\n'.join(report),encoding='utf-8')
    dump(OUT/'delivery_manifest.json',dict(report='C0_R1_MADQN_MULTI_SEED_REPORT.md',
        files={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='delivery_manifest.json'}))
    print(json.dumps(dict(final24k=final,training=training,best=[{k:r[k] for k in ('seed','slots','WSR_ep_mean')} for r in best]),ensure_ascii=False))


if __name__=='__main__':
    main()
