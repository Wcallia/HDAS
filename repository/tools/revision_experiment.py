import os
"""Small revision study. All outputs must live in a fresh, explicit directory.

Training calls the production MECRunner (including meta learning and PPO).
Evaluation loads the final checkpoint into fresh objects, never calls an optimizer,
stops workflow arrivals after slot 200, then drains the fixed admitted cohort.
"""
import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
from check_critic_consistency import build

CASES = {
    'full': [],
    # Historical paper Flat-MAPPO (run_convergence_comparison.bat comparison_amlas_base)
    'flat_hist': ['--no_gnn_fusion', '--no_dag_mask', '--no_meta_controller', '--no_policy_modulation',
                  '--no_reward_shaping', '--no_hierarchical_critic', '--fixed_alpha_cloud', '0.5'],
    'flat': ['--no_gnn_fusion', '--no_meta_controller', '--no_policy_modulation', '--no_hierarchical_critic'],
    # Flat-MAPPO (flat_hist) but keeping the DAG mask (ablation gap check)
    'flat_with_mask': ['--no_gnn_fusion', '--no_meta_controller', '--no_policy_modulation', '--no_reward_shaping',
                       '--no_hierarchical_critic', '--fixed_alpha_cloud', '0.5'],
    'no_dag': ['--no_gnn_fusion'],
    'no_temporal': ['--no_temporal_encoder'],
    'no_attention': ['--no_attention'],
    'no_grc': ['--lambda_global', '1.0', '--lambda_regional', '0.0'],
    'no_hierarchy': ['--no_meta_controller', '--no_policy_modulation', '--fixed_alpha_cloud', '0.5'],
}


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config_flags(case, seed, steps):
    return ['--episode_length', '200', '--num_env_steps', str(steps), '--seed', str(seed),
            '--num_servers', '4', '--num_clouds', '1', '--dag_type', 'general',
            '--dag_num_tasks', '8', '--data_chunk_length', '10', '--ppo_epoch', '15',
            '--num_mini_batch', '1', '--n_training_threads', '1', '--log_interval', '1',
            '--save_interval', '1000'] + CASES[case]


def train(cli):
    cli.output.mkdir(parents=True, exist_ok=False)
    flags = config_flags(cli.case, cli.seed, cli.steps) + (cli.env_flags.split() if cli.env_flags else [])
    args, runner = build(flags, run_dir=cli.output, device=cli.device)
    config = vars(args).copy()
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    dump(cli.output / 'manifest.json', dict(case=cli.case, seed=cli.seed, steps=cli.steps,
         flags=flags, config=config, device=cli.device, command=[sys.executable] + sys.argv,
         git_commit=commit, git_dirty=bool(subprocess.check_output(['git', 'status', '--porcelain'])),
         evaluation_protocol='revision_fixed_cohort_v1'))
    original_train = runner.train
    episode = 0
    started = time.perf_counter()
    last = started
    meta_initial = {k: v.detach().cpu().clone() for k, v in runner.meta_controller.network.state_dict().items()} if runner.meta_controller else {}

    def traced_train():
        nonlocal episode, last
        import os as _os
        if _os.environ.get('P1_SKIP_ROLLOUT_DUMP', '') != '1':
            arrays = {}
            for aid, buf in enumerate(runner.buffer):
                for key in ('obs', 'share_obs', 'actions', 'action_log_probs', 'value_preds', 'returns',
                            'rewards', 'masks', 'rnn_states', 'rnn_states_critic', 'available_actions', 'region_slots'):
                    value = getattr(buf, key)
                    if value is not None:
                        arrays[f'a{aid}/{key}'] = value
                for key, value in buf.actor_context.items():
                    arrays[f'a{aid}/context/{key}'] = value
            np.savez_compressed(cli.output / f'rollout_{episode:03d}.npz', **arrays)
        info = original_train()
        now = time.perf_counter()
        row = dict(episode=episode, steps=(episode + 1) * runner.episode_length,
                   seconds=now-last, elapsed_seconds=now-started,
                   agents=[{k: float(v) for k, v in x.items()} for x in info])
        assert all(math.isfinite(v) for x in row['agents'] for v in x.values()), 'nonfinite PPO diagnostic'
        with (cli.output / 'training.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(row) + '\n')
        print('REVISION_PROGRESS', json.dumps({k: v for k, v in row.items() if k != 'agents'}), flush=True)
        last = now
        episode += 1
        return info

    runner.train = traced_train
    runner.run()
    runner.save()  # explicit final checkpoint, not the last periodic save
    state = dict(actor_optimizers=[t.policy.actor_optimizer.state_dict() for t in runner.trainer],
                 critic_optimizers=[t.policy.critic_optimizer.state_dict() for t in runner.trainer],
                 python_rng=random.getstate(), numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state())
    if runner.meta_controller:
        state['meta_optimizer'] = runner.meta_controller.optimizer.state_dict()
    torch.save(state, cli.output / 'models' / 'training_state.pt')
    elapsed = time.perf_counter() - started
    meta_delta = max((float((v.detach().cpu() - meta_initial[k]).abs().max())
                      for k, v in runner.meta_controller.network.state_dict().items()), default=0) if runner.meta_controller else None
    dump(cli.output / 'complete.json', dict(seconds=elapsed, steps=cli.steps, meta_max_parameter_delta=meta_delta,
         checkpoint_sha256={p.name: sha(p) for p in (cli.output / 'models').glob('*.pt')}))
    runner.envs.close()
    runner.writter.close()


def workflow_record(wf, observed_time, cloud_ids=(), count_cloud_transfer=False):
    complete = wf.is_complete()
    makespan = float(wf.get_makespan()) if complete else None
    tasks = {str(tid): dict(status=t.status, placement=int(t.placement),
             start_time=float(t.start_time), finish_time=float(t.finish_time),
             compute_workload=float(t.compute_workload), input_size=float(t.input_size),
             output_size=float(t.output_size), predecessors=list(t.predecessors))
             for tid, t in wf.tasks.items()}
    edges = []
    try:
        edges = sorted([list(e) for e in wf.dag.edges()])
    except Exception:
        edges = []
    return dict(workflow_id=wf.workflow_id, create_time=float(wf.create_time),
                deadline_relative=float(wf.deadline), deadline_absolute=float(wf.create_time + wf.deadline),
                status=wf.status, observation_end=observed_time, completed=complete,
                success=bool(complete and makespan <= wf.deadline), makespan=makespan,
                cdc_kb=float(sum(wf.get_data_transfer_size(tid) for tid in wf.tasks)
                             + (sum(float(t.input_size) for t in wf.tasks.values() if int(t.placement) in cloud_ids)
                                if count_cloud_transfer else 0.0)),
                cdc_dep_kb=float(sum(wf.get_data_transfer_size(tid) for tid in wf.tasks)), tasks=tasks,
                edges=edges,
                preferred_agent_id=getattr(wf, "preferred_agent_id", None),
                # assigned_agent_ids filled by callers from assignment_log if needed
                )


LEGACY_SERVERS_POS = np.array([[250, 250], [750, 250], [250, 750], [750, 750]])  # 1000 m legacy layout
BASELINES = ['heft', 'heft_legacy', 'cloud_greedy', 'cloud_greedy_legacy', 'cloud_greedy_lookahead', 'all_cloud', 'all_local',
             'all_edge_nearest', 'least_loaded', 'eft_greedy', 'random']


def _xy(p):
    return np.asarray(p[:2], dtype=float)


def _avail_edges(world, avail):
    return [s for s in world.servers if s.id < len(avail) and avail[s.id] == 1]


def _cloud_action(world):
    return len(world.servers) + 1


def _subtask(world, agent):
    return world._current_agent_subtasks.get(agent.id, (None, None))


def _work(world, agent):
    st, _ = _subtask(world, agent)
    if st is not None:
        return float(st.compute_workload)
    return float(agent.state.task_e_s or 0.0)


def _dep_kb(world, agent, target_id):
    st, wf = _subtask(world, agent)
    if st is None or wf is None:
        return 0.0
    return sum(float(wf.tasks[p].output_size) for p in st.predecessors
               if int(wf.tasks[p].placement) >= 0 and int(wf.tasks[p].placement) != target_id)


def _eft(world, agent, a):
    """Estimated finish time of the visible subtask for action index a (uses live queue state)."""
    work = _work(world, agent)
    if a == 0:
        return work / max(agent.freq, 1e-9)
    if a <= len(world.servers):
        s = world.servers[a - 1]
        tx = world._edge_transmission_time(agent, s.id)
        if not np.isfinite(tx):
            return float('inf')
        rate_kb = float(agent.state.task_i_s or 1.0) / max(tx, 1e-9)
        return tx + _dep_kb(world, agent, s.id) / max(rate_kb, 1e-9) + world._edge_queue_wait_time(s) + work / s.freq
    # cloud: uses the same projection as the environment fallback (realism-aware when enabled)
    return world._projected_completion_time(agent, a)



def _heft_upward_rank(workflow, world):
    """rank(u) = work/f_ref + max over successors of (comm + rank(succ)); Topcuoglu 2002."""
    f_ref = max((float(s.freq) for s in world.servers), default=1e9)
    avg_bw = float(getattr(world, 'bandwidth', 20e6))
    memo = {}
    def rank(tid):
        if tid in memo:
            return memo[tid]
        t = workflow.tasks[tid]
        base = float(t.compute_workload) / f_ref
        if not t.successors:
            memo[tid] = base
            return base
        best = 0.0
        for succ in t.successors:
            comm = float(t.output_size) * 8000.0 / max(avg_bw, 1.0)
            best = max(best, comm + rank(succ))
        memo[tid] = base + best
        return memo[tid]
    return {tid: rank(tid) for tid in workflow.tasks}


def _heft_action(world, agent, avail, n):
    """Place the agent's *currently assigned* DAG subtask by min EFT (HEFT placement).

    Causal-information protocol (heft_audit 2026-11-03):
    - Use only the subtask already bound in `_current_agent_subtasks` (same assignment
      the env will execute for this agent). Do NOT pull an unassigned ready task from
      `workflow_manager` or rewrite `agent.task` sizes — that leaked foreign DAG
      compute onto background/idle agents and was unavailable to H-DAS/Flat/MADQN/CG.
    - Full structure of the *assigned* workflow remains usable via env helpers
      (e.g. `_cloud_upload_kb` dependency KB); upward rank is retained for diagnostics
      / future multi-ready arbitration but is not used to steal foreign ready tasks.
    - EFT uses `_projected_completion_time`: nominal freqs + *current* queue remainders
      + *current* channel gains — estimates, not oracle future realized runtimes.
    - If this agent has no assigned DAG subtask, place the actual bound Task (background
      under P0) with the same projector; never invent a phantom DAG workload.

    Implementation is shared with onpolicy.utils.eft_rule_placement so the P12
    fixed prior can freeze the same unit, tie-break and fallback. Behavior is
    unchanged: env-fixed task order + min-EFT, lowest index on ties.
    """
    st, wf = world._current_agent_subtasks.get(agent.id, (None, None))
    if st is not None and wf is not None:
        # Optional rank retained for logging only; not used to choose the action.
        _ = _heft_upward_rank(wf, world)
    from onpolicy.utils.eft_rule_placement import min_eft_placement_action
    return min_eft_placement_action(world, agent, avail, n)


def baseline_action(name, world, aid, obs, available, rng):
    agent = world.agents[aid]
    avail = getattr(agent, 'avail_action', None)
    if avail is None:
        avail = available
    avail = np.asarray(avail)
    n = len(avail)

    def repair(a):
        if a < n and avail[a] == 1:
            return int(a)
        return int(world._least_violating_fallback_action(agent))

    if name == 'all_local':
        return 0  # env repairs masked choices via its own fallback (recorded in 'repaired')
    if name == 'random':
        idx = np.flatnonzero(avail == 1)
        return int(rng.choice(idx)) if len(idx) else 0
    if name == 'all_cloud':
        return repair(_cloud_action(world))
    if name in ('cloud_greedy', 'cloud_greedy_legacy', 'cloud_greedy_lookahead'):
        # Rule of MyRunner.collect_greedy_cloud: workload > 1e6 cycles -> cloud, else nearest edge.
        # cloud_greedy_legacy: original (hardcoded 1000 m server layout, idle agent => not compute-intensive).
        # cloud_greedy / _lookahead: real server positions; an agent with no visible subtask is
        # treated as about to receive one (all DAG workloads are 0.5-5e9 >> 1e6 cycles). With
        # --assign_before_decision the subtask is visible and the rule is applied exactly.
        subtask, _ = _subtask(world, agent)
        is_comp = (subtask.compute_workload > 1e6) if subtask else (name != 'cloud_greedy_legacy')
        if is_comp and len(getattr(world, 'clouds', [])) > 0:
            a = min(_cloud_action(world), n - 1)
        elif name == 'cloud_greedy_legacy':
            pos = np.array([obs[-4] * 1000.0, obs[-3] * 1000.0])
            a = int(np.argmin(np.linalg.norm(LEGACY_SERVERS_POS - pos, axis=1))) + 1
        else:
            pos = _xy(agent.state.p_pos)
            a = int(np.argmin([np.linalg.norm(_xy(s.state.p_pos) - pos) for s in world.servers])) + 1
        return repair(a)
    if name == 'heft':
        # Topcuoglu HEFT (2002)-style: upward rank over DAG, schedule ready subtask by rank,
        # choose placement with min EFT using live queues + setting-A cloud physics.
        return int(_heft_action(world, agent, avail, n))
    if name == 'heft_legacy':
        # Same rule as MyRunner.collect_heft (NOT Topcuoglu HEFT: no upward rank / DAG ordering):
        # min EFT over local / each edge / cloud from agent.state task fields and live queues.
        from math import log2
        e_s = float(agent.state.task_e_s or 0.0); i_s = float(agent.state.task_i_s or 0.0)
        efts = [(0, e_s / (agent.action.v_resource_alloc * agent.freq))]
        nearest, dmin = None, float('inf')
        for s in world.servers:
            d = agent.state.distance_to_server.get(s.id, float('inf')) if agent.state.distance_to_server else float('inf')
            if d < dmin:
                dmin, nearest = d, s.id
            rate = 1e6
            if s.id in (agent.state.power_gain or {}):
                rate = world.bandwidth * log2(1 + agent.action.v_resource_alloc * agent.state.trans_pow
                                              * agent.state.power_gain[s.id] / world.b_noise_InW)
            q = sum(t['task'].remaining_computation for qq in s.priority_server.priority_queues.values() for t in qq)
            efts.append((s.id, i_s * 8000 / rate + q / s.priority_server.total_computation_power + e_s / s.freq))
        for ci, c in enumerate(world.clouds):
            rate = 1e6
            if nearest in (agent.state.power_gain or {}):
                rate = world.bandwidth * log2(1 + agent.action.v_resource_alloc * agent.state.trans_pow
                                              * agent.state.power_gain[nearest] / world.b_noise_InW)
            q = sum(t['task'].remaining_computation for qq in c.priority_server.priority_queues.values() for t in qq)
            efts.append((len(world.servers) + 1 + ci,
                         i_s * 8000 / rate + 2 * c.cloud_latency + q / c.priority_server.total_computation_power + e_s / c.freq))
        valid = [x for x in efts if x[0] < n and avail[x[0]] == 1]
        return int(min(valid, key=lambda x: x[1])[0]) if valid else repair(0)
    if name == 'all_edge_nearest':
        edges = _avail_edges(world, avail)
        if not edges:
            return 0
        pos = _xy(agent.state.p_pos)
        best = min(edges, key=lambda s: (round(float(np.linalg.norm(_xy(s.state.p_pos) - pos)), 3),
                                         world._edge_queue_wait_time(s)))
        return int(best.id)
    if name == 'least_loaded':
        cands = [(world._edge_queue_wait_time(s), s.id) for s in _avail_edges(world, avail)]
        c = _cloud_action(world)
        if c < n and avail[c] == 1:
            cl = world.clouds[0]
            load = world._cloud_queue_wait_time(cl)
            if getattr(cl, 'max_concurrency', 0) > 0:
                load = load * cl.freq / (cl.freq * cl.max_concurrency)
            cands.append((load, c))
        return int(min(cands)[1]) if cands else 0
    if name == 'eft_greedy':
        cands = [(_eft(world, agent, a), a) for a in range(n) if avail[a] == 1]
        cands = [x for x in cands if np.isfinite(x[0])]
        return int(min(cands)[1]) if cands else 0
    raise ValueError(name)


# ---- P3 diagnosis (read-only; enabled only when HDAS_DIAG=1) ----
_DIAG = os.environ.get('HDAS_DIAG') == '1'
_DIAG_PERTURB = tuple(float(x) for x in os.environ.get('HDAS_DIAG_PERTURB', '').split(',') if x.strip())
_DIAG_PROBS = {}
# ---- P3 stage 0: eval-time local-feasibility mask (HDAS_LOCAL_MASK=1; never read in training) ----
_LMASK_MODE = os.environ.get('HDAS_LOCAL_MASK', '').strip()  # '1' = always-mask-local; 'ontime_alt' = mask only if on-time alt exists
_LMASK = _LMASK_MODE in ('1', 'ontime_alt')
_FIRST_INFEAS = os.environ.get('HDAS_FIRST_INFEAS') == '1'
_P10 = os.environ.get('HDAS_P10_DECISION_DIAG') == '1'
def _lmask_check(world, aid):
    """Return (infeasible, info) using exactly the local-failure rule of local_cost/finish_local:
    t_local = exe_data / (v_resource_alloc * freq); failure iff t_local > task.delay_tol."""
    ag = world.agents[aid]
    if aid not in getattr(world, '_current_agent_subtasks', {}):
        return False, None
    task = getattr(ag, 'task', None)
    if task is None or getattr(task, '_state', None) in (2, 3):
        return False, None
    ex = getattr(world, 'execution', None)
    if ex is not None and ex.is_inflight(ag):
        return False, None
    v = float(ag.action.v_resource_alloc); f = float(ag.freq)
    t_local = float(task.exe_data) / (v * f)
    tol = float(task.delay_tol)
    st, wf = world._current_agent_subtasks[aid]
    now = float(world.time) * float(world.slot_time)
    env_t = float(world._projected_completion_time(ag, 0)); env_d = float(world._action_deadline(ag))
    info = dict(workflow_id=str(wf.workflow_id), subtask_id=str(st.task_id), owner=None if getattr(task, 'owner', None) is None else str(task.owner),
                compute=float(task.exe_data), freq=f, v_alloc=v, t_local=t_local, delay_tol=tol, now=now,
                remaining=float(wf.create_time + wf.deadline - now), env_projected_t0=env_t, env_action_deadline=env_d,
                crosscheck_consistent=bool((env_t > env_d) == (t_local > tol)))
    return t_local > tol, info
def _diag_install_hook(trainer):
    """Forward hook on the ACT layer: recompute (separately, no in-place) the
    final masked categorical probabilities. Output is not modified."""
    def hook(module, args, kwargs, output):
        with torch.no_grad():
            x = args[0]
            avail = args[1] if len(args) > 1 else kwargs.get('available_actions')
            lt = kwargs.get('logit_transform')
            logits = module.action_out.linear(x)
            if lt is not None:
                logits = lt(logits)
            if avail is not None:
                logits = logits.masked_fill(avail == 0, -1e10)
            _DIAG_PROBS['last'] = torch.softmax(logits, -1)[0].detach().cpu().numpy().tolist()
    return trainer.policy.actor.act.register_forward_hook(hook, with_kwargs=True)
def _diag_queue_len(node):
    ps = node.priority_server
    n = sum(len(q) for q in ps.priority_queues.values())
    n += len(getattr(ps, 'currently_processing', None) or [])
    n += len(getattr(node, 'batch_buffer', None) or []) + len(getattr(node, 'batch_processing', None) or [])
    return int(n)
def _diag_job_row(rec):
    job = rec.get('job')
    st = getattr(job, 'status', None)
    return dict(id=rec['id'], owner=None if rec.get('owner') is None else dict(rec['owner'].__dict__), agent=rec['agent'],
                target=rec['target'], admitted_slot=rec['admitted_slot'], computation=rec['computation'], deadline=rec['deadline'],
                retired=rec['retired'], consumed=rec['consumed'], cancellation=rec['cancellation'],
                communication_time=rec.get('communication_time'),
                job_status=None if st is None else str(getattr(st, 'name', st)),
                failure_reason=getattr(job, 'failure_reason', None), failure_slot=getattr(job, 'failure_slot', None),
                creation_slot=getattr(job, 'creation_slot', None), completion_slot=getattr(job, 'completion_slot', None),
                max_tolerance_delay=getattr(job, 'max_tolerance_delay', None),
                processed=getattr(job, 'processed_computation', None), remaining=getattr(job, 'remaining_computation', None))
def _jsonable(o):
    import dataclasses
    if dataclasses.is_dataclass(o): return dataclasses.asdict(o)
    return str(o)


@torch.no_grad()
def evaluate(cli):
    from onpolicy.utils.actor_context import capture_actor_context
    baseline = getattr(cli, 'baseline', None)
    if baseline:
        # Heuristic baseline: identical env flags to case 'full', no checkpoints loaded.
        cli.output.mkdir(parents=True, exist_ok=True)
        manifest = dict(case=f'baseline_{baseline}', seed=cli.seed, steps=0,
                        flags=config_flags('full', cli.seed, cli.steps) + (cli.env_flags.split() if cli.env_flags else []),
                        baseline=baseline,
                        git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                        evaluation_protocol='revision_fixed_cohort_v1')
    else:
        manifest = json.loads((cli.output / 'manifest.json').read_text(encoding='utf-8'))
        complete = json.loads((cli.output / 'complete.json').read_text())
    evaluation_dir = cli.output / getattr(cli, 'evaluation_dirname', 'evaluation')
    evaluation_dir.mkdir(parents=True, exist_ok=False)
    n_eval = int(getattr(cli, 'eval_episodes', 5))
    base_seed = int(getattr(cli, 'eval_seed_base', 10001) or 10001)
    test_seeds = tuple(range(base_seed, base_seed + n_eval))
    args, runner = build(manifest['flags'], run_dir=evaluation_dir, device=cli.device)
    if getattr(cli, 'workflow_trace_dir', ''):
        args.workflow_trace_dir = str(cli.workflow_trace_dir)
        # Also expose via env_flags path used by nested MECEnv(args)
    if baseline:
        dump(evaluation_dir / 'baseline_manifest.json', manifest)
    models = cli.output / 'models'
    before_hashes = {p.name: sha(p) for p in models.glob('*.pt')}
    if not baseline:
        assert before_hashes == complete['checkpoint_sha256']
    for aid, trainer in ([] if baseline else enumerate(runner.trainer)):
        trainer.policy.actor.load_state_dict(torch.load(models / f'actor_agent{aid}.pt', map_location=cli.device, weights_only=True))
        trainer.prep_rollout()
    if runner.meta_controller and not baseline:
        runner.meta_controller.network.load_state_dict(torch.load(models / 'meta_controller.pt', map_location=cli.device, weights_only=True))
        runner.meta_controller.network.eval()
    # Export the effective C0 env config actually used by this eval entry (not paper claims).
    try:
        import importlib.util as _ilu
        _cfg_path = Path(__file__).resolve().parent / 'export_c0_config.py'
        _spec = _ilu.spec_from_file_location('export_c0_config', _cfg_path)
        _mod = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_mod)
        _mod.export_effective_config(args, evaluation_dir / 'effective_config.json',
                                extra={'git_commit': manifest.get('git_commit'),
                                       'workflow_trace_dir': str(getattr(cli, 'workflow_trace_dir', '') or ''),
                                       'eval_seed_base': base_seed,
                                       'eval_episodes': n_eval,
                                       'baseline': baseline,
                                       'training_seed': manifest.get('seed'),
                                       'training_steps_protocol': manifest.get('steps')})
    except Exception as _cfg_exc:
        dump(evaluation_dir / 'effective_config_error.json', {'error': str(_cfg_exc)})
    all_records = []
    episodes = []
    for test_seed in test_seeds:
        random.seed(test_seed)
        np.random.seed(test_seed)
        torch.manual_seed(test_seed)
        from onpolicy.envs.my.MY_env import MECEnv
        env = MECEnv(args)
        world = env.world
        original_generate = world._generate_dag_workflows
        env.seed(test_seed)
        admitted = {}
        trace_dir = str(getattr(cli, 'workflow_trace_dir', '') or getattr(args, 'workflow_trace_dir', '') or '')
        if trace_dir:
            from onpolicy.envs.my.workflow_trace import install_trace_replay
            # Install BEFORE reset so init-position RNG is active during reset_world.
            install_trace_replay(world, trace_dir, test_seed)
            _orig_generate_for_admit = world._generate_dag_workflows
            def generate():
                _orig_generate_for_admit()
                admitted.update(world.workflow_manager.active_workflows)
            world._generate_dag_workflows = generate
        else:
            # No-trace official eval: isolate assign/mobility/channel/init_pos and
            # re-seed DAGGenerator from test_seed (same offsets as frozen traces).
            # This keeps compared arms on the same exogenous streams and DAG content
            # even when args.seed differs (e.g. baseline --seed 0 vs a trained manifest).
            # Does not change min-EFT placement semantics. Arrival isolation below is kept.
            from onpolicy.envs.my.workflow_trace import install_no_trace_eval_streams
            install_no_trace_eval_streams(world, test_seed)
            # Arrival/DAG generation uses an isolated stream, so policy-dependent
            # calls elsewhere cannot alter the admitted workflow set or deadlines.
            arrival_py = random.Random(test_seed + 900000).getstate()
            arrival_np = np.random.RandomState(test_seed + 900000).get_state()
            def generate():
                nonlocal arrival_py, arrival_np
                if world.time > 200:
                    return
                saved_py, saved_np = random.getstate(), np.random.get_state()
                random.setstate(arrival_py)
                np.random.set_state(arrival_np)
                original_generate()
                arrival_py, arrival_np = random.getstate(), np.random.get_state()
                random.setstate(saved_py)
                np.random.set_state(saved_np)
                admitted.update(world.workflow_manager.active_workflows)
            world._generate_dag_workflows = generate
        obs, _, available = env.reset()
        if _DIAG:
            if getattr(world, '_decision_log', None) is None:
                world._decision_log = []
            if getattr(world, '_assignment_log', None) is None:
                world._assignment_log = []
            diag_probe = []
            diag_hooks = [_diag_install_hook(t) for t in runner.trainer] if not baseline else []
        if _LMASK and not _DIAG:
            diag_hooks = [_diag_install_hook(t) for t in runner.trainer] if not baseline else []
        if _LMASK:
            mask_log = []; mask_stats = dict(triggers=0, all_invalid_kept_local=0, crosscheck_inconsistent=0, changed_from_local=0)

        rnn = np.zeros((args.num_agents, 1, args.recurrent_N, args.hidden_size), np.float32)
        masks = np.ones((1, 1), np.float32)
        p10_logger = None
        p10_hooks = []
        if _P10:
            from p10_decision_diag_v3 import P10Logger
            p10_logger = P10Logger(
                evaluation_dir,
                test_seed,
                method=os.environ.get('HDAS_P10_METHOD', 'heft' if baseline else 'hdas'),
                training_seed=None if baseline else manifest.get('seed'),
                scenario=os.environ.get('HDAS_P10_SCENARIO'),
            )
            # Prob hook is read-only (same as HDAS_DIAG); install only if not already on.
            if not baseline and not _DIAG and not _LMASK:
                p10_hooks = [_diag_install_hook(t) for t in runner.trainer]
        end_slot = 200
        actions_log = []
        first_infeas_log = []
        first_infeas_seen = set()
        policy_rng = np.random.RandomState(cli.seed)
        for slot in range(1, 2001):
            alpha = getattr(args, 'fixed_alpha_cloud', None)
            if runner.meta_controller and not baseline:
                alpha, _ = runner.meta_controller.get_action(runner.meta_controller.build_meta_state(world))
            chosen, onehot = [], []
            for aid, trainer in enumerate(runner.trainer):
                if baseline:
                    index = baseline_action(baseline, world, aid, obs[aid], available[aid], policy_rng)
                    chosen.append(index)
                    onehot.append(np.eye(env.action_space[aid].n)[index])
                    if p10_logger is not None:
                        p10_logger.maybe_log(
                            world=world, aid=aid, slot=slot, action=int(index),
                            avail=available[aid], probs=None,
                            heft_action=int(index) if baseline == 'heft' else None,
                            is_baseline_heft=(baseline == 'heft'),
                        )
                    continue
                context = capture_actor_context([env], aid, args, alpha, available_actions=available[aid])
                if _DIAG:
                    rnn_in = rnn[aid].copy()
                    _DIAG_PROBS.pop('last', None)
                av_used = np.asarray(available[aid])
                if _FIRST_INFEAS and not baseline and aid in getattr(world, '_current_agent_subtasks', {}):
                    try:
                        st_fi, wf_fi = world._current_agent_subtasks[aid]
                        wid = str(getattr(wf_fi, 'workflow_id', ''))
                        if wid and wid not in first_infeas_seen:
                            flat = np.asarray(av_used).ravel()
                            now_fi = float(world.time) * float(world.slot_time)
                            dl_fi = float(wf_fi.create_time) + float(wf_fi.deadline)
                            n_ontime = 0
                            for ai in range(int(flat.shape[0])):
                                if int(flat[ai]) != 1:
                                    continue
                                eft = float(world._projected_completion_time(world.agents[aid], ai))
                                if np.isfinite(eft) and (now_fi + eft) <= dl_fi + 1e-9:
                                    n_ontime += 1
                            if n_ontime == 0:
                                first_infeas_seen.add(wid)
                                first_infeas_log.append({
                                    'test_seed': int(test_seed),
                                    'slot': int(world.time),
                                    'workflow_id': wid,
                                    'subtask_id': str(getattr(st_fi, 'task_id', '')),
                                    'agent_id': int(aid),
                                    'n_avail': int(flat.sum()),
                                    'n_ontime': 0,
                                    'now': now_fi,
                                    'abs_deadline': dl_fi,
                                })
                    except Exception:
                        pass
                mrow = None
                if _LMASK and not baseline and int(av_used.ravel()[0]) == 1:
                    infeasible, minfo = _lmask_check(world, aid)
                    if minfo is not None and not minfo['crosscheck_consistent']:
                        mask_stats['crosscheck_inconsistent'] += 1
                    if infeasible:
                        _DIAG_PROBS.pop('last', None)
                        a0, _h0 = trainer.policy.act(np.asarray(obs[aid])[None], rnn[aid].copy(), masks,
                            av_used[None], deterministic=True, **context)
                        p0 = _DIAG_PROBS.get('last')
                        av_m = av_used.copy(); av_m.ravel()[0] = 0
                        # Decision-time EFT for every action index (uses only current queues/channels).
                        efts = []
                        for ai in range(len(av_used.ravel())):
                            if int(av_used.ravel()[ai]) != 1:
                                efts.append(dict(a=ai, available=False, eft=None, finish_abs=None))
                                continue
                            eft = float(world._projected_completion_time(world.agents[aid], ai))
                            fin = None if not np.isfinite(eft) else float(minfo['now'] + eft)
                            efts.append(dict(a=ai, available=True, eft=None if not np.isfinite(eft) else eft, finish_abs=fin))
                        q_edge = []
                        for node in world.servers:
                            ps = node.priority_server
                            q_edge.append(sum(len(q) for q in ps.priority_queues.values()) + len(getattr(ps, 'currently_processing', None) or []) + len(getattr(node, 'batch_buffer', None) or []) + len(getattr(node, 'batch_processing', None) or []))
                        q_cloud = []
                        for node in world.clouds:
                            ps = node.priority_server
                            q_cloud.append(sum(len(q) for q in ps.priority_queues.values()) + len(getattr(ps, 'currently_processing', None) or []) + len(getattr(node, 'batch_buffer', None) or []) + len(getattr(node, 'batch_processing', None) or []))
                        deadline_abs = float(world._current_agent_subtasks[aid][1].create_time + world._current_agent_subtasks[aid][1].deadline)
                        mrow = dict(slot=slot, agent=aid, **minfo, unmasked_argmax=int(a0.item()), unmasked_probs=p0,
                                    avail_before=[int(x) for x in av_used.ravel()], efts=efts, q_edge=q_edge, q_cloud=q_cloud,
                                    deadline_abs=deadline_abs)
                        # Class for attribution / ontime_alt rule: compare finish_abs to deadline_abs (decision-time only).
                        alts = [e for e in efts if e['a'] != 0 and e['available'] and e['eft'] is not None]
                        ontime = [e for e in alts if e['finish_abs'] is not None and e['finish_abs'] <= deadline_abs]
                        mrow['n_alt_finite'] = len(alts); mrow['n_alt_ontime'] = len(ontime)
                        mrow['class'] = 'has_ontime_alt' if ontime else ('only_late_alts' if alts else 'no_executable_alt')
                        if av_m.sum() == 0:
                            mask_stats['all_invalid_kept_local'] += 1; mrow['handling'] = 'all_invalid_kept_local'
                        elif _LMASK_MODE == 'ontime_alt' and mrow['class'] != 'has_ontime_alt':
                            # Do not mask: no decision-time on-time alternative.
                            mask_stats.setdefault('skipped_no_ontime_alt', 0); mask_stats['skipped_no_ontime_alt'] += 1
                            mrow['handling'] = 'skipped_no_ontime_alt'
                        else:
                            av_used = av_m; mask_stats['triggers'] += 1; mrow['handling'] = 'masked'
                        _DIAG_PROBS.pop('last', None)
                action, hidden = trainer.policy.act(np.asarray(obs[aid])[None], rnn[aid], masks,
                    np.asarray(av_used)[None], deterministic=True, **context)
                if mrow is not None:
                    mrow['final_action'] = int(action.item()); mrow['final_probs'] = _DIAG_PROBS.get('last')
                    if mrow['handling'] == 'masked' and mrow['unmasked_argmax'] == 0:
                        mask_stats['changed_from_local'] += 1
                    mask_log.append(mrow)
                if _DIAG and aid in getattr(world, '_current_agent_subtasks', {}):
                    st_, wf_ = world._current_agent_subtasks[aid]
                    row = dict(slot=slot, agent=aid, workflow_id=str(wf_.workflow_id), subtask_id=str(st_.task_id),
                               rem=float(wf_.create_time + wf_.deadline - world.time * world.slot_time),
                               obs2=float(np.asarray(obs[aid])[2]), action=int(action.item()),
                               probs=_DIAG_PROBS.get('last'), avail=[int(v) for v in np.asarray(available[aid]).ravel()],
                               q_edge=[_diag_queue_len(n) for n in world.servers], q_cloud=[_diag_queue_len(n) for n in world.clouds],
                               n_active_wf=len(world.workflow_manager.active_workflows), alpha=None if alpha is None else float(alpha))
                    pert = {}
                    for v in _DIAG_PERTURB:
                        o2 = np.array(obs[aid], dtype=np.float32, copy=True); o2[2] = v
                        with torch.no_grad():
                            trainer.policy.act(o2[None], rnn_in.copy(), masks, np.asarray(available[aid])[None], deterministic=True, **context)
                        pert[str(v)] = _DIAG_PROBS.get('last')
                    if pert:
                        row['perturb_probs_obs2'] = pert
                    diag_probe.append(row)
                rnn[aid] = hidden.cpu().numpy()
                index = int(action.item())
                chosen.append(index)
                onehot.append(np.eye(env.action_space[aid].n)[index])
                if p10_logger is not None:
                    # Read-only HEFT counterfactual at the same decision state (not applied).
                    try:
                        _av = np.asarray(available[aid]).ravel()
                        _heft_cf = int(_heft_action(world, world.agents[aid], _av, int(_av.shape[0])))
                    except Exception:
                        _heft_cf = None
                    p10_logger.maybe_log(
                        world=world, aid=aid, slot=slot, action=int(index),
                        avail=available[aid], probs=_DIAG_PROBS.get('last'),
                        heft_action=_heft_cf, is_baseline_heft=False,
                    )
            _pre_step_slot = slot
            obs, _, rewards, dones, infos, available = env.step(onehot)
            if p10_logger is not None:
                p10_logger.confirm(world)
            if _LMASK:
                for mrow in mask_log:
                    if mrow['slot'] == _pre_step_slot and 'submission_id' not in mrow:
                        ag = world.agents[mrow['agent']]
                        sid = getattr(getattr(ag, 'task', None), 'submission_id', None)
                        rec = getattr(world, 'execution', None).records.get(sid) if sid and getattr(world, 'execution', None) else None
                        mrow['submission_id'] = sid; mrow['submitted_target'] = None if rec is None else int(rec['target'])
            # Per-agent proposed actions retained for RNN continuity; per-subtask
            # proposed/post_repair/exec_device live in world._decision_log (no idle overcount).
            actions_log.append(dict(slot=slot, actions=chosen, alpha_cloud=alpha,
                action_selection='deterministic_argmax'))
            if slot == 200:
                end_slot = max(200, max((math.ceil((wf.create_time + wf.deadline) / world.slot_time)
                                        for wf in admitted.values()), default=200) + 1)
                assert end_slot <= 2000, ('drain horizon exceeds safety bound', end_slot)
            if slot >= end_slot:
                break
        cloud_ids = tuple(int(c.id) for c in world.clouds)
        count_ct = bool(getattr(args, 'cdc_count_cloud_transfer', False))
        records = [dict(test_seed=test_seed, **workflow_record(wf, world.time * world.slot_time, cloud_ids, count_ct))
                   for wf in admitted.values()]
        all_records.extend(records)
        if p10_logger is not None:
            p10_logger.attach_outcomes(world, list(admitted.values()))
            p10_logger.flush()
            for h in p10_hooks:
                h.remove()
            p10_hooks = []
        with (evaluation_dir / f'actions_seed{test_seed}.jsonl').open('w', encoding='utf-8') as f:
            for row in actions_log:
                f.write(json.dumps(row) + '\n')
        if _FIRST_INFEAS:
            _fi_path = evaluation_dir / f'first_infeas_seed{test_seed}.jsonl'
            with open(_fi_path, 'w', encoding='utf-8') as _fi_f:
                for _fi_row in first_infeas_log:
                    _fi_f.write(json.dumps(_fi_row) + '\n')
        # Paired-acceptance exogenous / assignment dumps (only when trace flag active)
        if getattr(world, '_assignment_log', None) is not None:
            with (evaluation_dir / f'assignments_seed{test_seed}.jsonl').open('w', encoding='utf-8') as f:
                for row in world._assignment_log:
                    f.write(json.dumps(row) + '\n')
        if getattr(world, '_exo_log', None) is not None:
            with (evaluation_dir / f'exo_seed{test_seed}.jsonl').open('w', encoding='utf-8') as f:
                for row in world._exo_log:
                    f.write(json.dumps(row) + '\n')
            # Compact hash trail for cross-method compare
            exo_hashes = [row.get('hash16') for row in world._exo_log]
            dump(evaluation_dir / f'exo_hashes_seed{test_seed}.json', {
                'test_seed': int(test_seed), 'n_slots': len(exo_hashes),
                'hashes': exo_hashes,
                'trail_sha256': __import__('hashlib').sha256(''.join(exo_hashes).encode()).hexdigest(),
            })
        if getattr(world, '_decision_log', None) is not None:
            with (evaluation_dir / f'decisions_seed{test_seed}.jsonl').open('w', encoding='utf-8') as f:
                for row in world._decision_log:
                    f.write(json.dumps(row) + '\n')

        if _DIAG:
            for h in diag_hooks:
                h.remove()
            ex = getattr(world, 'execution', None)
            with (evaluation_dir / f'diag_events_seed{test_seed}.jsonl').open('w', encoding='utf-8') as f:
                for row in (ex.events if ex is not None else []):
                    f.write(json.dumps(row, default=_jsonable) + '\n')
            with (evaluation_dir / f'diag_submissions_seed{test_seed}.jsonl').open('w', encoding='utf-8') as f:
                for rec in (ex.records.values() if ex is not None else []):
                    f.write(json.dumps(_diag_job_row(rec), default=_jsonable) + '\n')
            with (evaluation_dir / f'diag_probe_seed{test_seed}.jsonl').open('w', encoding='utf-8') as f:
                for row in diag_probe:
                    f.write(json.dumps(row, default=_jsonable) + '\n')
        if _LMASK:
            if not _DIAG:
                for h in diag_hooks:
                    h.remove()
            with (evaluation_dir / f'mask_triggers_seed{test_seed}.jsonl').open('w', encoding='utf-8') as f:
                for row in mask_log:
                    f.write(json.dumps(row, default=_jsonable) + '\n')
            dump(evaluation_dir / f'mask_stats_seed{test_seed}.json', dict(test_seed=int(test_seed), **mask_stats,
                 rule='mask local iff exe_data/(v_resource_alloc*freq) > task.delay_tol (local_cost/finish_local rule); all-invalid => keep local'))
        if getattr(world, '_reward_comp_log', None) is not None:
            with (evaluation_dir / f'reward_comp_seed{test_seed}.jsonl').open('w', encoding='utf-8') as f:
                for row in world._reward_comp_log:
                    f.write(json.dumps(row) + '\n')
            # Compact episode totals (sum over agents and slots)
            _rt = _rw = _rs = _tot = _cpen = 0.0
            _nwf = 0
            for row in world._reward_comp_log:
                _rt += float(row['r_task']); _rw += float(row['r_workflow']); _rs += float(row['r_system'])
                _tot += float(row['r_total']); _cpen += float(row.get('cloud_cost_penalty') or 0.0)
                if row.get('has_workflow_terminal'):
                    _nwf += 1
            dump(evaluation_dir / f'reward_totals_seed{test_seed}.json', {
                'test_seed': int(test_seed),
                'sum_r_task': _rt, 'sum_r_workflow_raw': _rw,
                'sum_r_system': _rs, 'sum_cloud_cost_penalty': _cpen,
                'sum_r_total': _tot,
                'n_workflow_terminal_events': _nwf,
                'n_agent_steps': len(world._reward_comp_log),
                'note': 'sum_r_total uses scenario weights omega_1*r_task + gamma_wf*r_workflow + omega_2*r_system - cloud_pen; r_system is shared world term counted once per agent per slot',
            })

        completed = [r for r in records if r['completed']]
        n_failed = sum(1 for r in records if r.get('status') == 'failed')
        n_late = sum(1 for r in records if r.get('completed') and not r.get('success') and r.get('status') != 'failed')
        n_unfin = sum(1 for r in records if (not r.get('completed')) and r.get('status') != 'failed')
        _exo_p = evaluation_dir / f'exo_hashes_seed{test_seed}.json'
        _exo_sha = None
        if _exo_p.is_file():
            _exo_sha = json.loads(_exo_p.read_text(encoding='utf-8')).get('trail_sha256')
        episodes.append(dict(
            test_seed=test_seed,
            arrived=len(records), admitted=len(records),
            completed=len(completed),
            success=sum(r['success'] for r in records),
            late=n_late, failed=n_failed, unfinished=n_unfin,
            WSR=100.0 * sum(r['success'] for r in records) / max(len(records), 1),
            AMS=float(np.mean([r['makespan'] for r in completed])) if completed else None,
            CDC=float(np.mean([r['cdc_kb'] for r in completed])) if completed else None,
            final_slot=world.time,
            exo_trail_sha256=_exo_sha,
        ))
        world._generate_dag_workflows = original_generate
        env.close()
    with (evaluation_dir / 'workflows.jsonl').open('w', encoding='utf-8') as f:
        for row in all_records:
            f.write(json.dumps(row, allow_nan=False) + '\n')
    completed = [r for r in all_records if r['completed']]
    summary = dict(case=manifest['case'], training_seed=manifest['seed'], training_steps=manifest['steps'],
        action_selection='deterministic_argmax',
        independent_training_replicates=1, test_episodes=len(test_seeds), admitted=len(all_records),
        completed=len(completed), successful=sum(r['success'] for r in all_records),
        failed=sum(r['status']=='failed' for r in all_records),
        unfinished=sum(not r['completed'] and r['status']!='failed' for r in all_records),
        WSR=100 * sum(r['success'] for r in all_records) / len(all_records),
        AMS=float(np.mean([r['makespan'] for r in completed])) if completed else None,
        CDC=float(np.mean([r['cdc_kb'] for r in completed])) if completed else None,
        AMS_population='completed workflows, including late completions',
        CDC_population='same completed workflows; placement-based KB, not measured link traffic',
        episodes=episodes, checkpoint_sha256=before_hashes)
    if baseline:
        # EXPLORATORY GRID NOTE: the histogram width must follow the evaluated
        # action space; historical M=4/n=8 runs keep n_act=6 and are unchanged.
        n_act = int(env.action_space[0].n)
        counts = np.zeros(n_act); tot = 0
        for ts in test_seeds:
            for line in (evaluation_dir / f'actions_seed{ts}.jsonl').open(encoding='utf-8'):
                row = json.loads(line)
                for a in row['actions']:
                    counts[a] += 1
                tot += len(row['actions'])
        summary['action_distribution_pct'] = {str(i): 100 * counts[i] / max(tot, 1) for i in range(n_act)}
        # repaired_pct from per-subtask decision log (not per-agent overcount)
        dec_n = 0; rep_n = 0
        for ts in test_seeds:
            dp = evaluation_dir / f'decisions_seed{ts}.jsonl'
            if not dp.is_file():
                continue
            for line in dp.open(encoding='utf-8'):
                if not line.strip():
                    continue
                row = json.loads(line)
                dec_n += 1
                if row.get('repaired') is not None:
                    rep_n += 1
        summary['decision_count'] = dec_n
        summary['repaired_pct'] = (100 * rep_n / dec_n) if dec_n else 0.0
    assert before_hashes == {p.name: sha(p) for p in models.glob('*.pt')}
    dump(evaluation_dir / 'summary.json', summary)
    runner.envs.close()
    runner.writter.close()
    print('EVALUATION', json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['train', 'evaluate'])
    parser.add_argument('--case', choices=CASES, default='full')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--steps', type=int, default=8000)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--baseline', choices=BASELINES, default=None)
    parser.add_argument('--env_flags', default='', help='extra env flags appended (train, and baseline evaluate), e.g. "--cloud_max_concurrency 8"')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preset', default=None, help='named env preset (tools/presets.py), prepended to --env_flags')
    parser.add_argument('--eval_episodes', type=int, default=5,
                        help='number of fixed-cohort eval episodes; seeds are 10001 .. 10000+N')
    parser.add_argument('--evaluation_dirname', default='evaluation',
                        help='subdir under --output for eval artifacts (default evaluation)')
    parser.add_argument('--eval_seed_base', type=int, default=10001,
                        help='first eval seed (use 10021+ / 10041+ for held-out cohorts)')
    parser.add_argument('--workflow_trace_dir', type=str, default='',
                        help='directory of frozen exogenous traces (test_seed_<N>.json); '
                             'empty keeps legacy DAGGenerator/arrival RNG behaviour')
    cli = parser.parse_args()
    if cli.preset:
        from presets import expand
        cli.env_flags = expand(cli.preset, cli.env_flags)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    (train if cli.mode == 'train' else evaluate)(cli)
