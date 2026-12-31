"""Assemble descriptive report from immutable records, without choosing models/results."""
from common import *
from runtime_io import FINAL_RUNTIME,DELIVERY_RUNTIME
import statistics,csv
from datetime import datetime,timezone

NAMES={'hdas':'H-DAS','heft':'HEFT / 固定 EFT','cloud_greedy':'Cloud-Greedy','flat':'Flat-MAPPO','madqn':'Adapted MADQN'}
def link(p,label=None):return f'[{label or Path(p).name}](<{Path(p).resolve().as_posix()}>)'
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def fmt(v,d=6):return 'NA' if v is None else f'{v:.{d}f}'
def ci(x,scale=1):return '['+', '.join(fmt(v*scale) for v in x)+']'

def run():
    result=load(HERE/'results/RESULTS.json');arms=load(HERE/'results/per_arm.json')
    assert load(HERE/'results/DELIVERY_INTEGRITY.json')['pass']
    train=load(HERE/'training_review/TRAINING_SUMMARY.json')['runs'];frozen=load(HERE/'FINAL_FREEZE.json')
    configs=load(HERE/'evidence/EFFECTIVE_CONFIGS.json');old=load(GRID/'results/RESULTS.json')
    trun=load(HERE/'runtime/train_result.json');erun=load(FINAL_RUNTIME/'result.json');start=load(HERE/'recovery_runtime/START.json')
    sourcecommit=git();lines=[]
    def add(s):lines.append(s+'\n')
    add('# C0 2×2 统一策略：学习基线补全与 200 个独立输入块确认报告')
    add(f'生成时间（UTC）：{datetime.now(timezone.utc).isoformat()}。报告生成代码 HEAD：`{sourcecommit}`。最终交付提交以本目录 DELIVERY.json 和 Git HEAD 为准。')
    add(f'**本轮判定：{result["verdict"]}。** 完成 8 个新增学习基线训练（各 32,000 环境槽），固定 H-DAS U_s1–U_s4 权重；56 个评估作业、11,200 个回合，200 个独立输入块。模型、输入、作业及独立指标复算均通过。')
    if result['verdict']=='PASS':
        add('在预定四场景等权、四个固定模型等权口径下，H-DAS 对四条基线的平均配对差均为正，四项单侧检验均通过 Holm 校正。该结论条件于本轮固定检查点与输入生成分布，不等于所有训练初始化或所有环境下的普遍优势。')
    else:
        bad=[NAMES[k] for k,v in result['primary'].items() if not(v['mean_strictly_positive'] and v['p_Holm']<=.05)]
        add('未同时满足全部门槛；未通过的比较：'+', '.join(bad)+'。完整保留全部模型、输入和负面结果，不选择种子、检查点或回合来改变判定。')
    add('P14、P15、P16、t163u、t178u 等历史判定及其适用范围保持不变；21001–21020、23001–23020 继续封存；本轮不启动后续实验，稿件仍暂缓。')
    add('## 1. 四格配置及物理资源')
    add(table(['场景','DAG任务 n','边缘 M','slack','ratio','总边缘 GHz','覆盖半径 m','故障'],
        [[c,n,m,10,10,configs[c]['hdas']['resources']['total_edge_GHz'],160,'未启用'] for c,(n,m) in CELLS.items()]))
    add('冻结配置来源：'+link(GRID/'CONFIG_MATRIX.json')+'；完整有效参数及隔离环境实际资源：'+link(HERE/'evidence/EFFECTIVE_CONFIGS.json')+'。每个 DAG 的 n 固定，回合中接纳的工作流个数则随输入变化。')
    rows=[]
    for m in [4,8]:
        for s in configs[f'n8_M{m}']['hdas']['resources']['servers']:
            rows.append([m,s['id'],str(s['position']),fmt(s['frequency_Hz']/1e9,9),s['coverage']])
    add(table(['M','物理服务器ID','位置 (m)','频率 (GHz)','覆盖 (m)'],rows))
    add('场地 400×400 m，槽长 0.05 s，十个 agent；云为 20 GHz、并发2、回传50 Mbps、单向延迟0.03 s。参考频率 f_ref 保持代码实际10 GHz。M=4→8 同时把总边缘频率和从24增至48 GHz，重新分配服务器频率并增加位置；原编号2–4的频率也改变。覆盖半径不变，但覆盖重叠、最近网关、可达性与排队资源条件改变。因此这不是隔离“只增加服务器数量、总算力不变”的实验。')
    add('统一学习策略使用 obs17/action10、max_servers8 的填充接口；M4幻影边缘槽掩码关闭，云动作索引9映射到物理云ID5；M8云物理ID9。规则基线使用原生物理动作接口，环境服务条件相同。')
    add('## 2. 方法、训练与固定检查点')
    rows=[]
    for name,v in frozen['models'].items():
        manifest=load(Path(v['run_dir'])/'manifest.json')
        rows.append([name,v['training_commit'],manifest.get('device','待核实'),32000,v['manifest_sha256'],link(v['run_dir'],'模型/manifest')])
    add(table(['模型','训练提交','设备','环境槽','manifest SHA256','路径'],rows))
    add('全部逐文件检查点 SHA256：'+link(HERE/'FINAL_FREEZE.json')+'；H-DAS 原始权重核对：'+link(HERE/'evidence/HDAS_CHECKPOINT_LOCK.json')+'。每个 seed 对四格复用同一组最终32k权重；每8k归档从未用于评分或选点。历史 H-DAS manifest 标记 git_dirty，完整权重锁与归档来源保留；不将 commit 字符串单独当作全部历史工作区字节的证明。')
    add('H-DAS 原 U_s1–U_s4 在 CUDA 训练，本轮新增基线在 CPU 训练；均为四格混合、种子1–4、每种子32k环境槽（含drain），不是每格各32k，也不等于每格恰好8k。设备/算法更新次数不同，不能按本轮墙钟直接比较算法效率。全部最终评估为 CPU，单进程线程1。')
    add('Flat-MAPPO 沿用 flat_hist：循环 actor、中心 critic，关闭H专属DAG融合/掩码、meta、调制与层级critic，固定alpha=.5，不加H专属EFT先验或β项；PPO15 epochs、lr5e-4、rollout200、chunk10、minibatch1、gamma1，共160次rollout更新/种子。')
    add('Adapted MADQN 沿用 C0-R1 方案：十个独立128×128 ReLU Q网络、Adam1e-3、gamma1、replay10000、warmup256、batch64、每槽一次更新，target每200更新；epsilon1→.05按32k衰减。每种子31,745次联合网络更新。只为统一四格增加显式opt-in尺寸支持和动态评估动作维度，不改变Q损失/target规则。')
    add('旧 P14/P15 学习基线为M4、obs13/action6、三种子24k，不能替代当前统一四格协议。两种基线重新训练；其算法结构与H专属先验/掩码有预定差异，因此这里是固定预算下的方法比较，不是所有算法内部操作完全相同的消融。奖励环境、背景任务有效资源占用和冻结物理配置沿用基线定义。')
    add('H-DAS 系统层 meta_controller 四个种子的初末最大参数差均为0；本轮沿用固定映射，未证明该系统层学到了控制策略，也未更新其权重。ValueNorm三项完整，最终复核见 '+link(HERE/'results/DELIVERY_INTEGRITY.json')+'。')
    add('### 2.1 实际训练暴露与预算尾部')
    rows=[]
    for name,v in train.items():
        for c,e in v['exposure']['cells'].items():rows.append([name,c,e['started_episodes'],e['completed_episodes'],e['slots'],e['dag_first_placements']])
    add(table(['训练','场景','启动回合','完整回合','实际环境槽','DAG子任务首次放置'],rows))
    add('来源：'+link(HERE/'evidence/TRAINING_EXPOSURE_CHECK.json')+' 与各 training/ run 下 exposure.json、episodes.jsonl、grid_mix.jsonl。每个完整四回合块四格恰好一次；各格时隙数不相等。首次放置按唯一(workflow,subtask)计数，不把背景作业动作计作DAG首次放置。预算末尾未完成回合留在原记录，不伪装为完成。旧H-DAS只有原始格回合曝光记录，不能从近似均衡回合数倒推每格8k槽；原报告中的这种推断不在本轮采用。')
    add('### 2.2 训练曲线与收敛范围')
    add('!['+'四种子训练曲线'+']('+ (HERE/'training_review/training_curves.png').as_posix()+')')
    add('每条线为一个种子，无置信带；固定4k窗口，完整回合按结束槽归窗，然后四格等权WSR。预算未完成尾部不计入“已完成回合WSR曲线”，仍计入训练曝光和原数据。下方损失分别为PPO critic loss与DQN TD均方损失，尺度不可互比，也不是性能指标。'+link(HERE/'training_review/curves.csv','曲线源数据')+'；'+link(HERE/'training_review/quarters.csv','8k窗口逐格结果')+'。')
    add('末两个8k窗口各格WSR仍有波动，MADQN TD损失随训练上升；这些记录未证明收敛，也不能据此认定性能退化的原因。未按曲线延长预算、选择种子或更换最终检查点。')
    add('## 3. 输入隔离、冻结与运行完整性')
    audit=load(HERE/'evidence/TEST_SEED_AUDIT.json');inputs=load(HERE/'evidence/FINAL_INPUT_HASHES.json')
    add(f'训练前协议提交98dcd0d；最终模型/代码/统计冻结提交f27bb1fdd6de851cabaab3df5a6589e5f5192556；输入哈希登记提交c752e6f619b13a48e7cfcc79d4f36223e2837729。扫描可访问 E 项目和既有 D 盘指针目录，共{audit["files_seen"]}文件、{audit["prior_input_records"]}条旧输入路径记录；32001–32200未发现占用。核对{inputs["prior_content_hashes_checked"]}个旧轨迹内容哈希，与本轮400个trace文件无交集。该保证限于列明的可访问账本/目录；不代表不可访问外部档案。')
    add('最终200块在模型与统计冻结之后生成。同n跨M共享同一trace（工作流、DAG、到达、deadline）；跨n使用同seed、相同到达时隙，但DAG内容不同。M改变信道维度，跨M不声称外生数组逐位相同。主比较只在同场景/同块内作方法配对，再平均四格。')
    add('每格14臂：H4+Flat4+MADQN4+HEFT1+Cloud-Greedy1。逐回合工作流指纹、接纳数和外生摘要跨所有臂一致；从任务完成时间、物理放置和工作流结局独立复算WSR/AMS/CDC，与生产summary一致。'+link(HERE/'results/INDEPENDENT_RECOMPUTE.json')+'；'+link(HERE/'results/DELIVERY_INTEGRITY.json')+'。')
    add('技术失败：首次 hdas_s1_n8_M8 在模型文件哈希的 read_bytes 处 MemoryError，退出1，未形成完整评估。实际系统分配失败原因未知。保留原目录/日志；其余3个完整作业复用。恢复只改流式哈希读取并最多两路错峰派发；所有模型、输入、评估语义、指标和统计脚本保持冻结。失败作业在新目录补齐，其余缺失作业按原协议执行。'+link(HERE/'RECOVERY.md')+'；'+link(HERE/'JOB_RESOLUTION.json')+'。')
    if FINAL_RUNTIME.name=='resume2_runtime':
        add('第一次恢复驱动在替换心跳文件时发生WinError5并退出。两个在途作业随后独立完成，完成标记及summary/workflows哈希通过，但父进程没有捕获其退出码，退出码标为未知。用户再次要求继续后，追加式心跳通过Windows共享锁、短暂拒绝和不完整尾行验收；核验并复用全部15个完整作业，只启动余下41个此前未运行作业。原运行目录及失败文件完整保留，累计费用计入孤立子进程结束前的执行时间；见 '+link(HERE/'RESUME2.md')+'。')
    add('## 4. 四场景等权主结果与判定')
    add(table(['方法','四场景等权 macro WSR (%)'],[[NAMES[k],fmt(v*100)] for k,v in result['macro_WSR_four_scene'].items()]))
    rows=[]
    for k,v in result['primary'].items():rows.append([NAMES[k],fmt(v['mean_difference']*100),ci(v['ci95_two_sided'],100),fmt(v['t']),v['df'],f'{v["p_one_sided"]:.12g}',f'{v["p_Holm"]:.12g}',v['wins'],v['ties'],v['losses'],'PASS' if v['mean_strictly_positive'] and v['p_Holm']<=.05 else 'FAIL'])
    add(table(['H−基线','平均差 pp','双侧95% CI pp','t','df','单侧 p','Holm p','正块','零块','负块','门槛'],rows))
    add('每个块先平均4个固定H模型和4个固定学习基线模型（不取最好seed），再对四格差值等权。统计单位n=200独立输入块，不是800个模型×输入样本，也不是工作流数。CI为配对t双侧95%区间，四个区间未作同时覆盖校正；主检验H1:E[d]>0，四项p作Holm校正。门槛以完整精度执行，均值符号另由精确有理数核验，表格显示精度不用于过线。零方差的事先约定见PROTOCOL。')
    add('t推断依赖独立输入块及均值抽样近似；有界WSR和天花板效应不保证单块差值正态。本轮没有把训练种子当作随机总体再外推，置信区间不包含重新训练模型所增加的全部不确定性；也未做基于结果的检验切换或输入剔除。')
    software=load(HERE/'evidence/STATISTICS_CHECK.json')
    add(f'统计软件：NumPy {software["numpy"]}、SciPy {software["scipy"]}；Python完整版本和配对t/Holm合成验证保存在 '+link(HERE/'evidence/STATISTICS_CHECK.json')+'。')
    add('主数据：'+link(HERE/'results/paired_blocks.json')+'；'+link(HERE/'results/RESULTS.json')+'。')
    add('## 5. 逐场景、逐种子与代价权衡')
    rows=[]
    for c in CELLS:
        for method in NAMES:
            a=[v for v in arms.values() if v['cell']==c and v['method']==method]
            rows.append([c,NAMES[method],fmt(statistics.mean(v['macro_WSR'] for v in a)*100),fmt(statistics.mean(v['pooled_WSR'] for v in a)*100),fmt(statistics.mean(v['AMS'] for v in a)),fmt(statistics.mean(v['CDC'] for v in a)),sum(v['late'] for v in a),sum(v['failed'] for v in a),sum(v['unfinished'] for v in a)])
    add(table(['场景','方法','mean macro WSR %','mean pooled WSR %','mean AMS s','mean CDC KB','迟到合计','失败合计','未完成合计'],rows))
    add('学习方法的各均值在四个seed之间等权。AMS、CDC先在每个模型的已完成工作流（含迟到）内池化，然后平均四模型；结局计数是四模型合计，重复的输入不代表更多独立样本。规则只有一个模型。macro WSR按回合等权；pooled WSR按接纳工作流总数加权。')
    rows=[]
    for c in CELLS:
        for method in NAMES:
            for v in sorted([v for v in arms.values() if v['cell']==c and v['method']==method],key=lambda x:x['seed']):
                rows.append([c,NAMES[method],v['seed'],fmt(v['macro_WSR']*100),fmt(v['pooled_WSR']*100),fmt(v['AMS']),fmt(v['CDC']),v['admitted'],v['success'],v['late'],v['failed'],v['unfinished']])
    add(table(['场景','方法','seed','macro %','pooled %','AMS s','CDC KB','接纳','按期','迟到','失败','未完成'],rows))
    rows=[]
    for c in CELLS:
        for b in ['heft','cloud_greedy','flat','madqn']:
            v=result['per_scene'][c+'__'+b]
            rows.append([c,NAMES[b],fmt(v['WSR']['mean_difference']*100),ci(v['WSR']['ci95_two_sided'],100),fmt(v['AMS'].get('mean_difference')),ci(v['AMS']['ci95_two_sided']) if 'ci95_two_sided'in v['AMS'] else 'NA',fmt(v['CDC'].get('mean_difference')),ci(v['CDC']['ci95_two_sided']) if 'ci95_two_sided'in v['CDC'] else 'NA',f'{v["AMS"]["n_blocks"]}/{v["CDC"]["n_blocks"]}'])
    add(table(['场景','H−基线','WSR差 pp','95% CI pp','AMS差 s','95% CI s','CDC差 KB','95% CI KB','AMS/CDC有效块'],rows))
    add('上述逐格区间均为描述性、未作多重比较校正；不依据逐格p重新改变主判定。AMS/CDC的配对差使用每回合完成者均值，先等权平均四模型，仅在相关所有模型均有完成工作流的块可定义；其有效块数与缺失数保留在RESULTS.json。这与上表先跨回合完成者池化的描述性均值口径不同。WSR使用全部200块。')
    add('AMS/CDC只描述各自完成集合的条件代价。WSR提高而CDC增加可报告为观测到的指标权衡；不能把相关性写成机制或以较低AMS掩盖失败/未完成工作流。')
    add('## 6. 与此前2×2探索结果并列')
    rows=[]
    for c in CELLS:
        om=statistics.mean(old['cells'][c][f'U_s{s}']['macro_WSR'] for s in SEEDS)
        ov=old['deltas'][c]['heft']['seed_mean'];nv=result['per_scene'][c+'__heft']['WSR']
        nm=statistics.mean(v['macro_WSR'] for v in arms.values() if v['cell']==c and v['method']=='hdas')*100
        rows.append([c,fmt(om),fmt(ov['mean']),ci(ov['ci']),fmt(nm),fmt(nv['mean_difference']*100),ci(nv['ci95_two_sided'],100)])
    add(table(['格','旧40块H WSR %','旧H−EFT pp','旧95% CI pp','新200块H WSR %','新H−EFT pp','新95% CI pp'],rows))
    add('旧结果为28001–28040的探索性验证，只含H、EFT与Cloud-Greedy；本轮32001–32200为模型/统计冻结后新输入，并补全学习基线。H权重相同，输入集合不相同，不能把新旧均值差当成跨轮配对改善，也不合并240块提高显著性。旧表沿用原冻结结果文件，来源 '+link(GRID/'results/RESULTS.json')+'；历史探索性质和判定保留。')
    add('## 7. 成本、局限与复算')
    probes=load(HERE/'evidence/TRAINING_PROBES.json')
    costs={'training_driver_seconds':trun['seconds'],'probe_budget_charge_seconds':trun['probe_budget_charge_seconds'],
           'probe_training_loop_seconds':sum(v['complete']['seconds'] for v in probes.values()),
           'training_budget_charged':trun['seconds']+trun['probe_budget_charge_seconds'],
           'first_eval_driver_seconds':start['prior_eval_seconds'],'development_eval_seconds':start['development_seconds'],
           'input_generation_seconds':start['input_generation_seconds'],'recovery_driver_seconds':erun['seconds'],
           'eval_budget_charged':erun['cumulative_budget_seconds'],'between_eval_attempts_wait_seconds':start['waiting_not_execution_seconds']}
    if FINAL_RUNTIME.name=='resume2_runtime':
        resume=load(HERE/'evidence/RESUME2_PREFLIGHT.json');resume_start=load(FINAL_RUNTIME/'START.json')
        costs['recovery1_including_orphans_execution_upper_bound_seconds']=resume['recovery1_execution_upper_bound_seconds']
        costs['resume2_preflight_seconds']=resume['preflight_seconds']
        costs['resume2_driver_seconds']=costs.pop('recovery_driver_seconds')
        costs['sealed_wait_after_all_old_processes_absent_seconds']=resume_start['sealed_wait_since_absence_seconds']
    add(table(['项目','秒'],[[k,fmt(v,3)] for k,v in costs.items()]))
    add('阶段墙钟按并发驱动执行计，不等于所有进程CPU秒之和。预检240秒为保守预算收费，不冒充实测；probe训练循环实测另列。首次失败与原3个成功作业包含在首次评估驱动耗时中，未重置预算。训练阶段上限28800秒、评估43200秒；单训练9000秒、单评估7200秒。历史H训练成本保留在原 complete.json，未计入本轮新增训练。')
    if FINAL_RUNTIME.name=='resume2_runtime':
        add('第二次技术恢复的累计计费从第一次恢复开始，保守计到2026-11-24 18:29:09（UTC+8）确认两个孤立子进程均已退出之时。该值是执行墙钟上界，不是精确退出计时；之后封存等待单列。复算时先设置 `$env:HDAS_GRID_FINAL_RUNTIME="resume2_runtime"` 与 `$env:HDAS_GRID_DELIVERY_RUNTIME="delivery2_runtime"`。新作业命令/退出记录位于 resume2_runtime/events.jsonl。')
    add(table(['训练','实测循环秒','完整回合','更新数'],[[k,fmt(v['loop_seconds'],3),v['complete_episodes'],v['updates']] for k,v in train.items()]))
    add('主要局限：固定四个H检查点的条件推断；两种基线在固定32k预算下未证明收敛；不同算法更新规则、先验与H专属掩码不同；M变化与总算力/布局耦合；meta未训练；AMS/CDC受完成者集合选择影响；可访问输入隔离核查不能覆盖未知外部档案。本轮结论不能替代封存盲测协议的历史判定或自动恢复稿件返修。')
    add('复算命令（工作目录为代码仓库根目录）：\n\n```powershell\nD:/python/python.exe -X utf8 -B docs/grid_confirm_20261124/finalize.py\nD:/python/python.exe -X utf8 -B docs/grid_confirm_20261124/delivery_integrity.py\nD:/python/python.exe -X utf8 -B docs/grid_confirm_20261124/training_review.py\nD:/python/python.exe -X utf8 -B docs/grid_confirm_20261124/make_report.py\n```\n训练/评估的逐作业完整命令已保存于runtime/events.jsonl、runtime/eval_events.jsonl、recovery_runtime/events.jsonl。重现时必须指定新的输出目录；不得覆盖本轮证据或在原目录重复启动。')
    add('## 8. 证据索引')
    for p,label in [(HERE/'PROTOCOL.md','预注册与预算'),(HERE/'TRAINING_FREEZE.json','训练代码冻结'),(HERE/'FINAL_FREEZE.json','最终模型/代码/统计冻结'),(HERE/'evidence/FINAL_INPUT_HASHES.json','逐输入SHA256'),(HERE/'evidence/TEST_SEED_AUDIT.json','账本及可访问目录核查'),(HERE/'JOB_RESOLUTION.json','全部正式作业的实际目录'),(HERE/'results/per_episode.csv','11200逐回合可复算数据'),(HERE/'results/per_arm.json','逐模型逐场景汇总'),(HERE/'results/RESULTS.json','精确主比较与逐格区间'),(HERE/'results/paired_blocks.json','800条比较记录，200独立块'),(HERE/'results/INDEPENDENT_RECOMPUTE.json','指标及同输入独立复算'),(HERE/'results/DELIVERY_INTEGRITY.json','最终模型/源码/输入完整性'),(HERE/'training_review/TRAINING_SUMMARY.json','训练曲线与收敛边界'),(OUT/'training','完整训练日志、配置与模型'),(OUT/'traces','全部冻结输入'),(HERE/'runtime','首次运行及训练日志'),(HERE/'recovery_runtime','恢复运行日志与成本')]:add('- '+link(p,label))
    add('新增训练原始逐更新证据在 training/{flat,madqn}_s1–s4 下 training.jsonl 或 q_updates.jsonl；逐回合在 episodes.jsonl。评估原始 workflows.jsonl、summary.json、effective_config.json、EVAL_COMPLETE.json、模型副本由JOB_RESOLUTION精确定位。新生成的大体积动作/外生日志采用无损gzip，LOG_ARCHIVE.json同时存原始与压缩SHA256，生成时已逐字节核验；不覆盖旧实验文件。所有本轮文件全量哈希索引见EVIDENCE_INDEX.json，仓库外原始数据保持可访问。')
    attempts=[]
    for stage,path in [('training',HERE/'runtime/events.jsonl'),('development',HERE/'development_runtime/eval_events.jsonl'),
                       ('initial_eval',HERE/'runtime/eval_events.jsonl'),('recovery_eval',HERE/'recovery_runtime/events.jsonl'),
                       ('resume2_eval',HERE/'resume2_runtime/events.jsonl')]:
        if not path.exists():continue
        for line in path.read_text(encoding='utf8').splitlines():
            row=json.loads(line)
            if row.get('event')=='exit':attempts.append({'stage':stage,**row})
    costs['all_attempt_exit_records']=attempts
    costs['postprocessing_timing_path']=str(DELIVERY_RUNTIME/'events.jsonl')
    dump(HERE/'results/COSTS.json',costs)
    (HERE/'REPORT.md').write_text('\n'.join(lines),encoding='utf8')
    print('REPORT_WRITTEN',result['verdict'])

if __name__=='__main__':run()
