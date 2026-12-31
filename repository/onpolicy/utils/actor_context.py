"""Detached actor inputs captured at the decision instant (one row per env)."""
from contextlib import contextmanager
import numpy as np
from onpolicy.algorithms.utils.dag_encoder import DAGEncoder

# P14: background-job cycles used only when capturing decision-time EFT for an
# agent with no bound DAG subtask. prepare() binds the 3e9-cycle job after the
# action, so the live agent may not yet expose that work. This constant and the
# context manager do not change bind / step / execute.
BACKGROUND_JOB_CYCLES = 3.0e9


@contextmanager
def unbound_background_work(world, agent, cycles=BACKGROUND_JOB_CYCLES):
    """Temporarily set task_e_s to background cycles for EFT capture.

    Yields True if the override was applied (no bound DAG subtask), else False.
    Always restores agent.state.task_e_s.
    """
    bound = False
    cur = getattr(world, '_current_agent_subtasks', None)
    if cur is not None and getattr(agent, 'id', None) in cur:
        bound = True
    if bound:
        yield False
        return
    state = agent.state
    old = getattr(state, 'task_e_s', None)
    try:
        state.task_e_s = float(cycles)
        yield True
    finally:
        state.task_e_s = old



def compute_intensive(world, agent, task, workflow, args):
    """I_comp indicator. Default 'legacy' is the original rule (bit-identical)."""
    mode = getattr(args, 'comp_threshold_mode', 'legacy') or 'legacy'
    if mode == 'legacy':
        return float(task.compute_workload > 1e6)
    if mode == 'median':
        works = [float(t.compute_workload) for t in workflow.tasks.values()] if workflow is not None else []
        return float(bool(works) and float(task.compute_workload) > float(np.median(works)))
    if mode == 'relative_eft':
        clouds = getattr(world, 'clouds', [])
        if not clouds:
            return 0.0
        cloud_a = len(world.servers) + 1
        t_local = world._projected_completion_time(agent, 0)
        t_cloud = world._projected_completion_time(agent, cloud_a)
        if not (np.isfinite(t_local) and np.isfinite(t_cloud)) or t_cloud <= 0:
            return 0.0
        return float(t_local / t_cloud > float(getattr(args, 'comp_ratio', 1.0)))
    raise ValueError(f'unknown comp_threshold_mode {mode}')


def capture_actor_context(envs, agent_id, args, alpha_cloud=None, available_actions=None):
    n = len(envs)
    context = {}
    if alpha_cloud is not None:
        context['alpha_cloud'] = np.broadcast_to(
            np.asarray(alpha_cloud, dtype=np.float32).reshape(-1, 1), (n, 1)).copy()
    use_fixed = bool(getattr(args, 'eft_fixed_prior', False))
    if not getattr(args, 'use_dag', False):
        if bool(getattr(args, 'heft_residual', False)):
            raise RuntimeError('heft_residual requires use_dag so placement_cost_feat can be cached at decision time')
        if use_fixed:
            raise RuntimeError('eft_fixed_prior requires use_dag so EFT and correction features can be cached at decision time')
        return context
    context.update(is_critical=np.zeros((n, 1), np.float32),
                   is_compute_intensive=np.zeros((n, 1), np.float32))
    use_eft = getattr(args, 'eft_prior', 'off') == 'learned'
    use_heft_residual = bool(getattr(args, 'heft_residual', False))
    use_soft = str(getattr(args, 'dag_mask_mode', 'hard') or 'hard') == 'soft' and getattr(args, 'use_dag_mask', True)
    n_act = 1 + len(envs[0].world.servers) + len(envs[0].world.clouds)
    # Opt-in M-agnostic interface: context arrays are built natively (per-world M)
    # then padded to max_servers at the end of this function.
    mm = int(getattr(args, 'max_servers', 0) or 0)
    pad_width = mm > len(envs[0].world.servers)
    if use_eft or use_fixed:
        if use_fixed:
            # Live decision-time EFT in float64 so the P12 prior matches the
            # rule baseline's ordering and exact ties. Non-finite EFT stays NaN
            # (not 0) so raw -EFT is not confused with a true 0s finish.
            # The learned eft_prior path below stays float32 for P11 reproducibility.
            context['eft'] = np.full((n, n_act), np.nan, dtype=np.float64)
            context['eft_fallback_action'] = np.zeros((n, 1), np.float32)
        else:
            context['eft'] = np.zeros((n, n_act), np.float32)
    if use_heft_residual or use_fixed:
        # [eft, comm, queue, rem_deadline_ratio] per action; decision-time only
        context['placement_cost_feat'] = np.zeros((n, n_act, 4), np.float32)
    if use_soft:
        from onpolicy.envs.my.dag_mask import SOFT_DAG_FEAT_DIM
        context['soft_dag'] = np.zeros((n, n_act, SOFT_DAG_FEAT_DIM), np.float32)
    if getattr(args, 'use_gnn_fusion', True):
        context.update(dag_features=np.zeros((n, 20, 7), np.float32),
                       dag_adj=np.zeros((n, 20, 20), np.float32),
                       dag_edge_features=np.zeros((n, 20, 20, 1), np.float32),
                       dag_node_mask=np.zeros((n, 20), np.float32))
    from onpolicy.utils.eft_rule_placement import min_eft_placement_action
    for i, env in enumerate(envs):
        agent = env.world.agents[agent_id]
        task, workflow = env.world._current_agent_subtasks.get(agent.id, (None, None))
        if task is not None:
            context['is_critical'][i, 0] = float(task.is_critical)
            context['is_compute_intensive'][i, 0] = compute_intensive(env.world, agent, task, workflow, args)
        world = env.world
        if use_eft:
            for a in range(context['eft'].shape[1]):
                t = world._projected_completion_time(agent, a)
                context['eft'][i, a] = float(t) if np.isfinite(t) else 0.0  # 0 = invalid (ignored)
        if use_fixed:
            # P14: if this agent has no bound DAG subtask, EFT and the fallback
            # action use the background-job cycles in the same projection.
            with unbound_background_work(world, agent):
                avail_row = None
                if available_actions is not None and not pad_width:
                    avail_row = np.asarray(available_actions)
                    if avail_row.ndim == 2:
                        avail_row = avail_row[i]
                    avail_row = avail_row.ravel()
                else:
                    avail_row = np.array([
                        1 if world._is_action_available(agent, a) else 0 for a in range(n_act)
                    ], dtype=np.int32)
                for a in range(n_act):
                    t = world._projected_completion_time(agent, a)
                    context['eft'][i, a] = float(t) if np.isfinite(t) else np.nan
                context['eft_fallback_action'][i, 0] = float(min_eft_placement_action(world, agent, avail_row, n_act))
                now = float(world.time) * float(world.slot_time)
                abs_dl = None
                if workflow is not None:
                    abs_dl = float(workflow.create_time) + float(workflow.deadline)
                rem_ratio = 0.0
                if abs_dl is not None and abs_dl > 1e-12:
                    rem_ratio = float(max(0.0, abs_dl - now) / abs_dl)
                n_serv = len(world.servers)
                for a in range(n_act):
                    eft = world._projected_completion_time(agent, a)
                    eft_v = float(eft) if np.isfinite(eft) else 0.0
                    if a == 0:
                        comm_v, queue_v = 0.0, 0.0
                    elif a <= n_serv:
                        tt = world._edge_transmission_time(agent, a)
                        comm_v = float(tt) if np.isfinite(tt) else 0.0
                        queue_v = float(world._edge_queue_wait_time(world.servers[a - 1]))
                    else:
                        nearest = world._nearest_reachable_edge_id(agent)
                        if nearest is None:
                            nearest = world._nearest_alive_edge_id(agent)
                        if nearest is None:
                            comm_v = 0.0
                        else:
                            tt = world._edge_transmission_time(agent, nearest)
                            cloud = world.clouds[a - n_serv - 1]
                            backhaul = 2.0 * float(getattr(cloud, 'cloud_latency', 0.0))
                            comm_v = (float(tt) if np.isfinite(tt) else 0.0) + backhaul
                        queue_v = float(world._cloud_queue_wait_time(world.clouds[a - n_serv - 1]))
                    context['placement_cost_feat'][i, a] = (eft_v, comm_v, queue_v, rem_ratio)
        if use_heft_residual and not use_fixed:
            now = float(world.time) * float(world.slot_time)
            abs_dl = None
            if workflow is not None:
                abs_dl = float(workflow.create_time) + float(workflow.deadline)
            rem_ratio = 0.0
            if abs_dl is not None and abs_dl > 1e-12:
                rem_ratio = float(max(0.0, abs_dl - now) / abs_dl)
            n_serv = len(world.servers)
            for a in range(n_act):
                eft = world._projected_completion_time(agent, a)
                eft_v = float(eft) if np.isfinite(eft) else 0.0
                if a == 0:
                    comm_v, queue_v = 0.0, 0.0
                elif a <= n_serv:
                    tt = world._edge_transmission_time(agent, a)
                    comm_v = float(tt) if np.isfinite(tt) else 0.0
                    queue_v = float(world._edge_queue_wait_time(world.servers[a - 1]))
                else:
                    nearest = world._nearest_reachable_edge_id(agent)
                    if nearest is None:
                        nearest = world._nearest_alive_edge_id(agent)
                    if nearest is None:
                        comm_v = 0.0
                    else:
                        tt = world._edge_transmission_time(agent, nearest)
                        cloud = world.clouds[a - n_serv - 1]
                        backhaul = 2.0 * float(getattr(cloud, 'cloud_latency', 0.0))
                        comm_v = (float(tt) if np.isfinite(tt) else 0.0) + backhaul
                    queue_v = float(world._cloud_queue_wait_time(world.clouds[a - n_serv - 1]))
                context['placement_cost_feat'][i, a] = (eft_v, comm_v, queue_v, rem_ratio)
        if task is None:
            continue
        if use_soft:
            context['soft_dag'][i] = env.world.soft_dag_features(agent)
        if 'dag_features' in context:
            if len(workflow.tasks) > 20:
                raise ValueError('DAG exceeds frozen 20-node padding; refusing silent truncation')
            for key, tensor in zip(('dag_features', 'dag_adj', 'dag_edge_features', 'dag_node_mask'),
                                   DAGEncoder.build_node_features(workflow)):
                context[key][i] = tensor.numpy()
    if bool(getattr(args, 'heft_residual', False)) and 'placement_cost_feat' not in context:
        raise RuntimeError('heft_residual requires placement_cost_feat in actor context; refusing silent omit')
    if use_fixed:
        for key in ('eft', 'eft_fallback_action', 'placement_cost_feat'):
            if key not in context:
                raise RuntimeError('eft_fixed_prior requires %s in actor context; refusing silent omit' % key)
    if pad_width:
        widths = {len(e.world.servers) for e in envs}
        if len(widths) != 1:
            raise RuntimeError('padded actor context expects one edge count per rollout, got %r' % (widths,))
        from onpolicy.envs.my.grid_interface import pad_context
        context = pad_context(context, [e.world for e in envs], mm)
    return context
