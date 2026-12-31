# -*- coding: utf-8 -*-
"""Apply the P14 KL-loss and background-EFT implementation patches.

Idempotent: skips a file if already patched. Refuses to write if an expected
anchor is missing or not unique. Does not touch historical results.
"""
from __future__ import annotations

import sys
from pathlib import Path


def replace_once(text, old, new, path):
    n = text.count(old)
    if n == 0:
        raise SystemExit('pattern not found in %s:\n---\n%s\n---' % (path, old[:300]))
    if n != 1:
        raise SystemExit('pattern not unique (%d) in %s:\n---\n%s\n---' % (n, path, old[:300]))
    return text.replace(old, new)


def patch_actor_context(path: Path):
    text = path.read_text(encoding='utf-8')
    if 'unbound_background_work' in text:
        print('SKIP already patched', path)
        return False
    old_import = (
        '"""Detached actor inputs captured at the decision instant (one row per env)."""\n'
        'import numpy as np\n'
        'from onpolicy.algorithms.utils.dag_encoder import DAGEncoder\n'
    )
    new_import = (
        '"""Detached actor inputs captured at the decision instant (one row per env)."""\n'
        'from contextlib import contextmanager\n'
        'import numpy as np\n'
        'from onpolicy.algorithms.utils.dag_encoder import DAGEncoder\n'
        '\n'
        '# P14: background-job cycles used only when capturing decision-time EFT for an\n'
        '# agent with no bound DAG subtask. prepare() binds the 3e9-cycle job after the\n'
        '# action, so the live agent may not yet expose that work. This constant and the\n'
        '# context manager do not change bind / step / execute.\n'
        'BACKGROUND_JOB_CYCLES = 3.0e9\n'
        '\n'
        '\n'
        '@contextmanager\n'
        'def unbound_background_work(world, agent, cycles=BACKGROUND_JOB_CYCLES):\n'
        '    """Temporarily set task_e_s to background cycles for EFT capture.\n'
        '\n'
        '    Yields True if the override was applied (no bound DAG subtask), else False.\n'
        '    Always restores agent.state.task_e_s.\n'
        '    """\n'
        '    bound = False\n'
        '    cur = getattr(world, \'_current_agent_subtasks\', None)\n'
        '    if cur is not None and getattr(agent, \'id\', None) in cur:\n'
        '        bound = True\n'
        '    if bound:\n'
        '        yield False\n'
        '        return\n'
        '    state = agent.state\n'
        '    old = getattr(state, \'task_e_s\', None)\n'
        '    try:\n'
        '        state.task_e_s = float(cycles)\n'
        '        yield True\n'
        '    finally:\n'
        '        state.task_e_s = old\n'
        '\n'
    )
    text = replace_once(text, old_import, new_import, path)

    old_block = (
        "        if use_fixed:\n"
        "            avail_row = None\n"
        "            if available_actions is not None:\n"
        "                avail_row = np.asarray(available_actions)\n"
        "                if avail_row.ndim == 2:\n"
        "                    avail_row = avail_row[i]\n"
        "                avail_row = avail_row.ravel()\n"
        "            else:\n"
        "                avail_row = np.array([\n"
        "                    1 if world._is_action_available(agent, a) else 0 for a in range(n_act)\n"
        "                ], dtype=np.int32)\n"
        "            for a in range(n_act):\n"
        "                t = world._projected_completion_time(agent, a)\n"
        "                context['eft'][i, a] = float(t) if np.isfinite(t) else np.nan\n"
        "            context['eft_fallback_action'][i, 0] = float(min_eft_placement_action(world, agent, avail_row, n_act))\n"
        "            now = float(world.time) * float(world.slot_time)\n"
    )
    new_block = (
        "        if use_fixed:\n"
        "            # P14: if this agent has no bound DAG subtask, EFT and the fallback\n"
        "            # action use the background-job cycles in the same projection.\n"
        "            with unbound_background_work(world, agent):\n"
        "                avail_row = None\n"
        "                if available_actions is not None:\n"
        "                    avail_row = np.asarray(available_actions)\n"
        "                    if avail_row.ndim == 2:\n"
        "                        avail_row = avail_row[i]\n"
        "                    avail_row = avail_row.ravel()\n"
        "                else:\n"
        "                    avail_row = np.array([\n"
        "                        1 if world._is_action_available(agent, a) else 0 for a in range(n_act)\n"
        "                    ], dtype=np.int32)\n"
        "                for a in range(n_act):\n"
        "                    t = world._projected_completion_time(agent, a)\n"
        "                    context['eft'][i, a] = float(t) if np.isfinite(t) else np.nan\n"
        "                context['eft_fallback_action'][i, 0] = float(min_eft_placement_action(world, agent, avail_row, n_act))\n"
        "                now = float(world.time) * float(world.slot_time)\n"
    )
    text = replace_once(text, old_block, new_block, path)

    # The placement_cost_feat body of use_fixed still has the old indent
    # (12 spaces). Re-indent through the end of that block only. The
    # use_heft_residual block that follows must stay at the original indent.
    old_rest = (
        "            abs_dl = None\n"
        "            if workflow is not None:\n"
        "                abs_dl = float(workflow.create_time) + float(workflow.deadline)\n"
        "            rem_ratio = 0.0\n"
        "            if abs_dl is not None and abs_dl > 1e-12:\n"
        "                rem_ratio = float(max(0.0, abs_dl - now) / abs_dl)\n"
        "            n_serv = len(world.servers)\n"
        "            for a in range(n_act):\n"
        "                eft = world._projected_completion_time(agent, a)\n"
        "                eft_v = float(eft) if np.isfinite(eft) else 0.0\n"
        "                if a == 0:\n"
        "                    comm_v, queue_v = 0.0, 0.0\n"
        "                elif a <= n_serv:\n"
        "                    tt = world._edge_transmission_time(agent, a)\n"
        "                    comm_v = float(tt) if np.isfinite(tt) else 0.0\n"
        "                    queue_v = float(world._edge_queue_wait_time(world.servers[a - 1]))\n"
        "                else:\n"
        "                    nearest = world._nearest_reachable_edge_id(agent)\n"
        "                    if nearest is None:\n"
        "                        nearest = world._nearest_alive_edge_id(agent)\n"
        "                    if nearest is None:\n"
        "                        comm_v = 0.0\n"
        "                    else:\n"
        "                        tt = world._edge_transmission_time(agent, nearest)\n"
        "                        cloud = world.clouds[a - n_serv - 1]\n"
        "                        backhaul = 2.0 * float(getattr(cloud, 'cloud_latency', 0.0))\n"
        "                        comm_v = (float(tt) if np.isfinite(tt) else 0.0) + backhaul\n"
        "                    queue_v = float(world._cloud_queue_wait_time(world.clouds[a - n_serv - 1]))\n"
        "                context['placement_cost_feat'][i, a] = (eft_v, comm_v, queue_v, rem_ratio)\n"
        "        if use_heft_residual and not use_fixed:\n"
    )
    new_rest = (
        "                abs_dl = None\n"
        "                if workflow is not None:\n"
        "                    abs_dl = float(workflow.create_time) + float(workflow.deadline)\n"
        "                rem_ratio = 0.0\n"
        "                if abs_dl is not None and abs_dl > 1e-12:\n"
        "                    rem_ratio = float(max(0.0, abs_dl - now) / abs_dl)\n"
        "                n_serv = len(world.servers)\n"
        "                for a in range(n_act):\n"
        "                    eft = world._projected_completion_time(agent, a)\n"
        "                    eft_v = float(eft) if np.isfinite(eft) else 0.0\n"
        "                    if a == 0:\n"
        "                        comm_v, queue_v = 0.0, 0.0\n"
        "                    elif a <= n_serv:\n"
        "                        tt = world._edge_transmission_time(agent, a)\n"
        "                        comm_v = float(tt) if np.isfinite(tt) else 0.0\n"
        "                        queue_v = float(world._edge_queue_wait_time(world.servers[a - 1]))\n"
        "                    else:\n"
        "                        nearest = world._nearest_reachable_edge_id(agent)\n"
        "                        if nearest is None:\n"
        "                            nearest = world._nearest_alive_edge_id(agent)\n"
        "                        if nearest is None:\n"
        "                            comm_v = 0.0\n"
        "                        else:\n"
        "                            tt = world._edge_transmission_time(agent, nearest)\n"
        "                            cloud = world.clouds[a - n_serv - 1]\n"
        "                            backhaul = 2.0 * float(getattr(cloud, 'cloud_latency', 0.0))\n"
        "                            comm_v = (float(tt) if np.isfinite(tt) else 0.0) + backhaul\n"
        "                        queue_v = float(world._cloud_queue_wait_time(world.clouds[a - n_serv - 1]))\n"
        "                    context['placement_cost_feat'][i, a] = (eft_v, comm_v, queue_v, rem_ratio)\n"
        "        if use_heft_residual and not use_fixed:\n"
    )
    text = replace_once(text, old_rest, new_rest, path)
    path.write_text(text, encoding='utf-8')
    print('PATCHED', path)
    return True


def patch_config(path: Path):
    text = path.read_text(encoding='utf-8')
    if 'eft_kl_beta' in text:
        print('SKIP already patched', path)
        return False
    old = (
        '    parser.add_argument("--eft_fixed_prior_scale", type=float, default=1.0,\n'
        '                        help="P13: fixed positive scalar lambda multiplying only the EFT prior. "\n'
        '                             "Not learned. Default 1.0 preserves P12. Ignored unless --eft_fixed_prior.")\n'
        '\n'
        '    return parser\n'
    )
    new = (
        '    parser.add_argument("--eft_fixed_prior_scale", type=float, default=1.0,\n'
        '                        help="P13: fixed positive scalar lambda multiplying only the EFT prior. "\n'
        '                             "Not learned. Default 1.0 preserves P12. Ignored unless --eft_fixed_prior.")\n'
        '    parser.add_argument("--eft_kl_beta", type=float, default=0.0,\n'
        '                        help="P14: coefficient of the training-time term beta*KL(pi_EFT || pi_theta). "\n'
        '                             "0 disables the term (P13 path). Frozen after calibration on training-"\n'
        '                             "generator data; not chosen from development or blind WSR. "\n'
        '                             "Requires --eft_fixed_prior. No extra rule at inference.")\n'
        '\n'
        '    return parser\n'
    )
    text = replace_once(text, old, new, path)
    path.write_text(text, encoding='utf-8')
    print('PATCHED', path)
    return True


def patch_act(path: Path):
    text = path.read_text(encoding='utf-8')
    if '_capture_masked_logits' in text:
        print('SKIP already patched', path)
        return False
    old = (
        '                logits = _mask_discrete_logits(logits, available_actions, "masked_fill")\n'
        '                from .distributions import FixedCategorical\n'
        '                action_logits = FixedCategorical(logits=logits)\n'
        '            else:\n'
        '                action_logits = self.action_out(x, available_actions)\n'
        '            action_log_probs = _cast_dist_tensor(action_logits.log_probs(action), x.dtype)\n'
        '            if active_masks is not None:\n'
        '                dist_entropy = (action_logits.entropy()*active_masks.squeeze(-1)).sum()/active_masks.sum()\n'
        '            else:\n'
        '                dist_entropy = action_logits.entropy().mean()\n'
        '            dist_entropy = _cast_dist_tensor(dist_entropy, x.dtype)\n'
        '        \n'
        '        return action_log_probs, dist_entropy\n'
    )
    new = (
        '                logits = _mask_discrete_logits(logits, available_actions, "masked_fill")\n'
        '                if getattr(self, \'_capture_masked_logits\', False):\n'
        '                    # P14: same masked logits that build the Categorical (float64\n'
        '                    # when the fixed EFT prior is on). Used only to form the\n'
        '                    # training-time KL term; default return is unchanged.\n'
        '                    self._last_masked_logits = logits\n'
        '                else:\n'
        '                    self._last_masked_logits = None\n'
        '                from .distributions import FixedCategorical\n'
        '                action_logits = FixedCategorical(logits=logits)\n'
        '            else:\n'
        '                action_logits = self.action_out(x, available_actions)\n'
        '                self._last_masked_logits = None\n'
        '            action_log_probs = _cast_dist_tensor(action_logits.log_probs(action), x.dtype)\n'
        '            if active_masks is not None:\n'
        '                dist_entropy = (action_logits.entropy()*active_masks.squeeze(-1)).sum()/active_masks.sum()\n'
        '            else:\n'
        '                dist_entropy = action_logits.entropy().mean()\n'
        '            dist_entropy = _cast_dist_tensor(dist_entropy, x.dtype)\n'
        '        \n'
        '        return action_log_probs, dist_entropy\n'
    )
    text = replace_once(text, old, new, path)
    path.write_text(text, encoding='utf-8')
    print('PATCHED', path)
    return True


def patch_actor(path: Path):
    text = path.read_text(encoding='utf-8')
    if '_eft_kl_beta' in text:
        print('SKIP already patched', path)
        return False
    old = (
        '            self.heft_residual_head = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 1))\n'
        '            nn.init.zeros_(self.heft_residual_head[2].weight)\n'
        '            nn.init.zeros_(self.heft_residual_head[2].bias)\n'
        '        # Soft DAG mask: learnable per-action logit bias from constraint features (never hard-zeros).\n'
    )
    new = (
        '            self.heft_residual_head = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 1))\n'
        '            nn.init.zeros_(self.heft_residual_head[2].weight)\n'
        '            nn.init.zeros_(self.heft_residual_head[2].bias)\n'
        '        # P14: training-time KL(pi_EFT || pi_theta). 0 keeps the P13 path.\n'
        '        self._eft_kl_beta = float(getattr(args, \'eft_kl_beta\', 0.0) or 0.0)\n'
        '        if (self._eft_kl_beta < 0.0) or (not math.isfinite(self._eft_kl_beta)):\n'
        '            raise RuntimeError(\'eft_kl_beta must be a finite non-negative scalar, got %r\' % (self._eft_kl_beta,))\n'
        '        if self._eft_kl_beta > 0.0:\n'
        '            if not bool(self._eft_fixed_prior):\n'
        '                raise RuntimeError(\'eft_kl_beta>0 requires --eft_fixed_prior (teacher uses the same EFT prior)\')\n'
        '            self.act._capture_masked_logits = True\n'
        '        self._last_masked_logits = None\n'
        '        # Soft DAG mask: learnable per-action logit bias from constraint features (never hard-zeros).\n'
    )
    text = replace_once(text, old, new, path)

    old_ev = (
        '            action_log_probs, dist_entropy = self.act.evaluate_actions(\n'
        '                actor_features, action, available_actions,\n'
        '                active_masks=active_masks if self._use_policy_active_masks else None,\n'
        '                logit_transform=logit_transform_fn)\n'
        '\n'
        '        return action_log_probs, dist_entropy\n'
    )
    new_ev = (
        '            action_log_probs, dist_entropy = self.act.evaluate_actions(\n'
        '                actor_features, action, available_actions,\n'
        '                active_masks=active_masks if self._use_policy_active_masks else None,\n'
        '                logit_transform=logit_transform_fn)\n'
        '            if float(getattr(self, \'_eft_kl_beta\', 0.0) or 0.0) > 0.0:\n'
        '                self._last_masked_logits = getattr(self.act, \'_last_masked_logits\', None)\n'
        '            else:\n'
        '                self._last_masked_logits = None\n'
        '\n'
        '        return action_log_probs, dist_entropy\n'
    )
    text = replace_once(text, old_ev, new_ev, path)
    path.write_text(text, encoding='utf-8')
    print('PATCHED', path)
    return True


def patch_r_mappo(path: Path):
    text = path.read_text(encoding='utf-8')
    if 'eft_kl_beta' in text or '_eft_kl_beta' in text:
        print('SKIP already patched', path)
        return False
    old_imp = (
        'from onpolicy.utils.util import get_gard_norm, huber_loss, mse_loss\n'
        'from onpolicy.utils.valuenorm import ValueNorm\n'
        'from onpolicy.algorithms.utils.util import check\n'
    )
    new_imp = (
        'from onpolicy.utils.util import get_gard_norm, huber_loss, mse_loss\n'
        'from onpolicy.utils.valuenorm import ValueNorm\n'
        'from onpolicy.utils.eft_kl import mean_kl_from_logits\n'
        'from onpolicy.algorithms.utils.util import check\n'
    )
    text = replace_once(text, old_imp, new_imp, path)

    old_init = (
        '        self._p1_actor_decision_mask = bool(getattr(args, \'p1_actor_decision_mask\', False))\n'
        '        self._p1_decision_stats = {\'batches\': 0, \'samples\': 0, \'decision_samples\': 0,\n'
        '                                   \'policy_loss_sum\': 0.0, \'entropy_sum\': 0.0, \'actor_grad_sum\': 0.0}\n'
    )
    new_init = (
        '        self._p1_actor_decision_mask = bool(getattr(args, \'p1_actor_decision_mask\', False))\n'
        '        self._p1_decision_stats = {\'batches\': 0, \'samples\': 0, \'decision_samples\': 0,\n'
        '                                   \'policy_loss_sum\': 0.0, \'entropy_sum\': 0.0, \'actor_grad_sum\': 0.0}\n'
        '        self._eft_kl_beta = float(getattr(args, \'eft_kl_beta\', 0.0) or 0.0)\n'
        '        self._last_eft_kl = 0.0\n'
    )
    text = replace_once(text, old_init, new_init, path)

    old_loss = (
        '        self.policy.actor_optimizer.zero_grad()\n'
        '\n'
        '        if update_actor and not actor_batch_empty:\n'
        '            (policy_loss - entropy_term * self.entropy_coef).backward()\n'
    )
    new_loss = (
        '        self.policy.actor_optimizer.zero_grad()\n'
        '\n'
        '        actor_loss = policy_loss - entropy_term * self.entropy_coef\n'
        '        self._last_eft_kl = 0.0\n'
        '        if update_actor and not actor_batch_empty and self._eft_kl_beta > 0.0:\n'
        '            logits = getattr(self.policy.actor, \'_last_masked_logits\', None)\n'
        '            if logits is None:\n'
        '                raise RuntimeError(\n'
        '                    \'eft_kl_beta>0 but evaluate_actions did not stash masked policy logits; \'\n'
        '                    \'teacher KL cannot be formed\'\n'
        '                )\n'
        '            teacher = self.policy.actor._fixed_eft_prior_scores(\n'
        '                logits,\n'
        '                critic_extra.get(\'eft\', None),\n'
        '                available_actions_batch,\n'
        '                critic_extra.get(\'eft_fallback_action\', None),\n'
        '            )\n'
        '            kl = mean_kl_from_logits(teacher, logits, actor_masks_batch)\n'
        '            if not torch.isfinite(kl).all():\n'
        '                raise RuntimeError(\'P14 KL term is not finite\')\n'
        '            self._last_eft_kl = float(kl.detach().cpu().item())\n'
        '            actor_loss = actor_loss + (kl.to(dtype=actor_loss.dtype) * self._eft_kl_beta)\n'
        '\n'
        '        if update_actor and not actor_batch_empty:\n'
        '            actor_loss.backward()\n'
    )
    text = replace_once(text, old_loss, new_loss, path)

    # Free the stashed logits after the actor step (or skip) so the graph
    # does not leak across minibatches.
    old_ret = (
        '        return value_loss, critic_grad_norm, policy_loss, dist_entropy, actor_grad_norm, imp_weights\n'
    )
    new_ret = (
        '        if hasattr(self.policy.actor, \'_last_masked_logits\'):\n'
        '            self.policy.actor._last_masked_logits = None\n'
        '        if hasattr(self.policy.actor, \'act\') and hasattr(self.policy.actor.act, \'_last_masked_logits\'):\n'
        '            self.policy.actor.act._last_masked_logits = None\n'
        '        return value_loss, critic_grad_norm, policy_loss, dist_entropy, actor_grad_norm, imp_weights\n'
    )
    text = replace_once(text, old_ret, new_ret, path)

    old_info = (
        '        train_info[\'value_loss\'] = 0\n'
        '        train_info[\'policy_loss\'] = 0\n'
        '        train_info[\'dist_entropy\'] = 0\n'
    )
    new_info = (
        '        train_info[\'value_loss\'] = 0\n'
        '        train_info[\'policy_loss\'] = 0\n'
        '        train_info[\'dist_entropy\'] = 0\n'
        '        train_info[\'eft_kl\'] = 0\n'
    )
    text = replace_once(text, old_info, new_info, path)

    old_acc = (
        '                train_info[\'ratio\'] += float(imp_weights.mean().item())\n'
    )
    new_acc = (
        '                train_info[\'ratio\'] += float(imp_weights.mean().item())\n'
        '                train_info[\'eft_kl\'] += float(getattr(self, \'_last_eft_kl\', 0.0) or 0.0)\n'
    )
    text = replace_once(text, old_acc, new_acc, path)

    path.write_text(text, encoding='utf-8')
    print('PATCHED', path)
    return True


def patch_retrain_driver(path: Path):
    text = path.read_text(encoding='utf-8')
    if 'empty CUDA_VISIBLE_DEVICES' in text or 'strip() == ""' in text:
        print('SKIP already patched', path)
        return False
    old = (
        '        cmd = job["cmd"](out)\n'
        '        env = os.environ.copy()\n'
        '        logf = open(lp, "a", encoding="utf-8")\n'
    )
    new = (
        '        cmd = job["cmd"](out)\n'
        '        env = os.environ.copy()\n'
        '        # An empty CUDA_VISIBLE_DEVICES hides every GPU; pop it so Flat-\n'
        '        # MAPPO can use cuda. Do not set it to an empty string.\n'
        '        cv = env.get("CUDA_VISIBLE_DEVICES")\n'
        '        if cv is not None and str(cv).strip() == "":\n'
        '            env.pop("CUDA_VISIBLE_DEVICES", None)\n'
        '        for k in ("HDAS_DIAG", "HDAS_P10_DECISION_DIAG", "HDAS_LOCAL_MASK"):\n'
        '            env.pop(k, None)\n'
        '        logf = open(lp, "a", encoding="utf-8")\n'
    )
    text = replace_once(text, old, new, path)
    path.write_text(text, encoding='utf-8')
    print('PATCHED', path)
    return True


def main():
    repo = Path(sys.argv[1])
    print('REPO', repo)
    changed = []
    if patch_actor_context(repo / 'onpolicy' / 'utils' / 'actor_context.py'):
        changed.append('actor_context.py')
    if patch_config(repo / 'onpolicy' / 'config.py'):
        changed.append('config.py')
    if patch_act(repo / 'onpolicy' / 'algorithms' / 'utils' / 'act.py'):
        changed.append('act.py')
    if patch_actor(repo / 'onpolicy' / 'algorithms' / 'r_mappo' / 'algorithm' / 'r_actor_critic.py'):
        changed.append('r_actor_critic.py')
    if patch_r_mappo(repo / 'onpolicy' / 'algorithms' / 'r_mappo' / 'r_mappo.py'):
        changed.append('r_mappo.py')
    if patch_retrain_driver(repo / 'docs' / 'p14_eft_kl' / 'run_baseline_retrain.py'):
        changed.append('run_baseline_retrain.py')
    print('CHANGED', changed)
    return 0


if __name__ == '__main__':
    sys.exit(main())
