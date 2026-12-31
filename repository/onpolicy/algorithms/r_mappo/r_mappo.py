import numpy as np
import torch
import torch.nn as nn
from onpolicy.utils.util import get_gard_norm, huber_loss, mse_loss
from onpolicy.utils.valuenorm import ValueNorm
from onpolicy.utils.eft_kl import mean_kl_from_logits
from onpolicy.algorithms.utils.util import check

class R_MAPPO():
    """
    Trainer class for MAPPO to update policies.
    :param args: (argparse.Namespace) arguments containing relevant model, policy, and env information.
    :param policy: (R_MAPPO_Policy) policy to update.
    :param device: (torch.device) specifies the device to run on (cpu/gpu).
    """
    def __init__(self,
                 args,
                 policy,
                 device=torch.device("cpu")):

        self.device = device
        self.tpdv = dict(dtype=torch.float32, device=device)
        self.policy = policy

        self.clip_param = args.clip_param
        self.ppo_epoch = args.ppo_epoch
        self.num_mini_batch = args.num_mini_batch
        self.data_chunk_length = args.data_chunk_length
        self.value_loss_coef = args.value_loss_coef
        self.entropy_coef = args.entropy_coef
        self.max_grad_norm = args.max_grad_norm       
        self.huber_delta = args.huber_delta

        self._use_recurrent_policy = args.use_recurrent_policy
        self._use_naive_recurrent = args.use_naive_recurrent_policy
        self._use_max_grad_norm = args.use_max_grad_norm
        self._use_clipped_value_loss = args.use_clipped_value_loss
        self._use_huber_loss = args.use_huber_loss
        self._use_popart = args.use_popart
        self._use_valuenorm = args.use_valuenorm
        self._use_value_active_masks = args.use_value_active_masks
        self._use_policy_active_masks = args.use_policy_active_masks
        self._p1_actor_decision_mask = bool(getattr(args, 'p1_actor_decision_mask', False))
        self._p1_decision_stats = {'batches': 0, 'samples': 0, 'decision_samples': 0,
                                   'policy_loss_sum': 0.0, 'entropy_sum': 0.0, 'actor_grad_sum': 0.0}
        self._eft_kl_beta = float(getattr(args, 'eft_kl_beta', 0.0) or 0.0)
        self._last_eft_kl = 0.0
        
        assert (self._use_popart and self._use_valuenorm) == False, ("self._use_popart and self._use_valuenorm can not be set True simultaneously")
        
        if self._use_popart:
            self.value_normalizer = self.policy.critic.v_out
        elif self._use_valuenorm:
            self.value_normalizer = ValueNorm(1, device=self.device)
        else:
            self.value_normalizer = None

    def cal_value_loss(self, values, value_preds_batch, return_batch, active_masks_batch):
        """
        Calculate value function loss.
        :param values: (torch.Tensor) value function predictions.
        :param value_preds_batch: (torch.Tensor) "old" value  predictions from data batch (used for value clip loss)
        :param return_batch: (torch.Tensor) reward to go returns.
        :param active_masks_batch: (torch.Tensor) denotes if agent is active or dead at a given timesep.

        :return value_loss: (torch.Tensor) value function loss.
        """
        value_pred_clipped = value_preds_batch + (values - value_preds_batch).clamp(-self.clip_param,
                                                                                        self.clip_param)
        if self._use_popart or self._use_valuenorm:
            self.value_normalizer.update(return_batch)
            error_clipped = self.value_normalizer.normalize(return_batch) - value_pred_clipped
            error_original = self.value_normalizer.normalize(return_batch) - values
        else:
            error_clipped = return_batch - value_pred_clipped
            error_original = return_batch - values

        if self._use_huber_loss:
            value_loss_clipped = huber_loss(error_clipped, self.huber_delta)
            value_loss_original = huber_loss(error_original, self.huber_delta)
        else:
            value_loss_clipped = mse_loss(error_clipped)
            value_loss_original = mse_loss(error_original)

        if self._use_clipped_value_loss:
            value_loss = torch.max(value_loss_original, value_loss_clipped)
        else:
            value_loss = value_loss_original

        if self._use_value_active_masks:
            value_loss = (value_loss * active_masks_batch).sum() / active_masks_batch.sum()
        else:
            value_loss = value_loss.mean()

        return value_loss

    def ppo_update(self, sample, update_actor=True):
        """
        Update actor and critic networks.
        :param sample: (Tuple) contains data batch with which to update networks.
        :update_actor: (bool) whether to update actor network.

        :return value_loss: (torch.Tensor) value function loss.
        :return critic_grad_norm: (torch.Tensor) gradient norm from critic up9date.
        ;return policy_loss: (torch.Tensor) actor(policy) loss value.
        :return dist_entropy: (torch.Tensor) action entropies.
        :return actor_grad_norm: (torch.Tensor) gradient norm from actor update.
        :return imp_weights: (torch.Tensor) importance sampling weights.
        """
        critic_extra = {}
        if len(sample) > 0 and isinstance(sample[-1], dict):
            critic_extra = {k: v for k, v in sample[-1].items() if v is not None}
            sample = sample[:-1]
        if len(sample) == 12:
            share_obs_batch, obs_batch, rnn_states_batch, rnn_states_critic_batch, actions_batch, \
            value_preds_batch, return_batch, masks_batch, active_masks_batch, old_action_log_probs_batch, \
            adv_targ, available_actions_batch = sample
        else:
            share_obs_batch, obs_batch, rnn_states_batch, rnn_states_critic_batch, actions_batch, \
            value_preds_batch, return_batch, masks_batch, active_masks_batch, old_action_log_probs_batch, \
            adv_targ, available_actions_batch, _ = sample

        old_action_log_probs_batch = check(old_action_log_probs_batch).to(**self.tpdv)
        adv_targ = check(adv_targ).to(**self.tpdv)
        value_preds_batch = check(value_preds_batch).to(**self.tpdv)
        return_batch = check(return_batch).to(**self.tpdv)
        active_masks_batch = check(active_masks_batch).to(**self.tpdv)

        # P1: keep evaluate_actions identical to baseline (active_masks) for memory/parity.
        # Apply decision_masks only to the policy surrogate; scale entropy by decision fraction.
        decision_masks_batch = critic_extra.pop('decision_masks', None)
        if decision_masks_batch is not None:
            decision_masks_batch = check(decision_masks_batch).to(**self.tpdv)
        if self._p1_actor_decision_mask and decision_masks_batch is not None:
            actor_masks_batch = active_masks_batch * decision_masks_batch
        else:
            actor_masks_batch = active_masks_batch
        actor_batch_empty = bool(self._p1_actor_decision_mask and float(actor_masks_batch.sum().item()) < 1.0)

        # Reshape to do in a single forward pass for all steps
        if bool(getattr(self.policy.actor, '_heft_residual', False)):
            if 'placement_cost_feat' not in critic_extra or critic_extra['placement_cost_feat'] is None:
                raise RuntimeError(
                    'heft_residual actor update missing placement_cost_feat in minibatch extras; '
                    'feature must come from decision-time rollout cache'
                )
        if bool(getattr(self.policy.actor, '_eft_fixed_prior', False)):
            for _k in ('eft', 'eft_fallback_action', 'placement_cost_feat'):
                if _k not in critic_extra or critic_extra[_k] is None:
                    raise RuntimeError(
                        'eft_fixed_prior actor update missing %s in minibatch extras; '
                        'feature must come from decision-time rollout cache' % _k
                    )
        values, action_log_probs, dist_entropy = self.policy.evaluate_actions(share_obs_batch,
                                                                              obs_batch, 
                                                                              rnn_states_batch, 
                                                                              rnn_states_critic_batch, 
                                                                              actions_batch, 
                                                                              masks_batch, 
                                                                              available_actions_batch,
                                                                              active_masks_batch,
                                                                              **critic_extra)
        # actor update
        imp_weights = torch.exp(action_log_probs - old_action_log_probs_batch)

        surr1 = imp_weights * adv_targ
        surr2 = torch.clamp(imp_weights, 1.0 - self.clip_param, 1.0 + self.clip_param) * adv_targ

        # P2 diagnostics (read-only, no_grad; does not affect loss/gradients/RNG).
        with torch.no_grad():
            _am = active_masks_batch.reshape(-1)
            _n = _am.sum().clamp(min=1.0)
            _lr = (action_log_probs - old_action_log_probs_batch).sum(dim=-1).reshape(-1)
            _iw = imp_weights.reshape(imp_weights.shape[0], -1).mean(dim=-1)
            _adv = adv_targ.reshape(-1)
            self._p2_last_diag = {
                'approx_kl': float(((-_lr) * _am).sum() / _n),
                'approx_kl_k3': float((((torch.exp(_lr) - 1.0) - _lr) * _am).sum() / _n),
                'clip_fraction': float((((_iw - 1.0).abs() > self.clip_param).float() * _am).sum() / _n),
                'adv_mean': float((_adv * _am).sum() / _n),
                'adv_abs_mean': float((_adv.abs() * _am).sum() / _n),
                'adv_std': float(torch.sqrt((((_adv - (_adv * _am).sum() / _n) ** 2) * _am).sum() / _n)),
            }

        if self._use_policy_active_masks or self._p1_actor_decision_mask:
            denom = actor_masks_batch.sum().clamp(min=1.0)
            policy_action_loss = (-torch.sum(torch.min(surr1, surr2),
                                             dim=-1,
                                             keepdim=True) * actor_masks_batch).sum() / denom
        else:
            policy_action_loss = -torch.sum(torch.min(surr1, surr2), dim=-1, keepdim=True).mean()

        policy_loss = policy_action_loss
        # stats
        self._p1_decision_stats['batches'] += 1
        self._p1_decision_stats['samples'] += int(active_masks_batch.numel())
        self._p1_decision_stats['decision_samples'] += int(actor_masks_batch.sum().item()) if self._p1_actor_decision_mask else int(active_masks_batch.sum().item())

        # Entropy: weight by decision/active ratio so empty decision batches contribute 0.
        if self._p1_actor_decision_mask:
            frac = (actor_masks_batch.sum() / active_masks_batch.sum().clamp(min=1.0)).detach()
            entropy_term = dist_entropy * frac
        else:
            entropy_term = dist_entropy

        self.policy.actor_optimizer.zero_grad()

        actor_loss = policy_loss - entropy_term * self.entropy_coef
        self._last_eft_kl = 0.0
        if update_actor and not actor_batch_empty and self._eft_kl_beta > 0.0:
            logits = getattr(self.policy.actor, '_last_masked_logits', None)
            if logits is None:
                raise RuntimeError(
                    'eft_kl_beta>0 but evaluate_actions did not stash masked policy logits; '
                    'teacher KL cannot be formed'
                )
            teacher = self.policy.actor._fixed_eft_prior_scores(
                logits,
                critic_extra.get('eft', None),
                available_actions_batch,
                critic_extra.get('eft_fallback_action', None),
            )
            kl = mean_kl_from_logits(teacher, logits, actor_masks_batch)
            if not torch.isfinite(kl).all():
                raise RuntimeError('P14 KL term is not finite')
            self._last_eft_kl = float(kl.detach().cpu().item())
            weighted_kl = kl.to(dtype=actor_loss.dtype) * self._eft_kl_beta
            actor_loss = actor_loss + weighted_kl
            probe = getattr(self, '_training_signal_probe', None)
            if probe is not None:
                probe(self, policy_action_loss, weighted_kl, kl, entropy_term, actor_loss,
                      logits, teacher, action_log_probs, imp_weights, actor_masks_batch)

        if update_actor and not actor_batch_empty:
            actor_loss.backward()
            # P11 diagnostic: residual-head grad norms (no effect on update math)
            if bool(getattr(self.policy.actor, '_heft_residual', False)) or bool(getattr(self.policy.actor, '_eft_fixed_prior', False)):
                _rg = {}
                for _n, _p in self.policy.actor.named_parameters():
                    if 'heft_residual' in _n or 'p12_meta_head' in _n or _n.startswith('act.action_out'):
                        _rg[_n] = float(_p.grad.norm().item()) if _p.grad is not None else None
                # Group norms for modules that feed delta_theta (P12 validity).
                _groups = {'backbone': 0.0, 'attention': 0.0, 'dag': 0.0, 'rnn': 0.0,
                           'actor_head': 0.0, 'p12_meta': 0.0, 'residual': 0.0, 'other': 0.0}
                def _gname(n):
                    if n.startswith('base'):
                        return 'backbone'
                    if n.startswith('attention'):
                        return 'attention'
                    if n.startswith('dag_') or n.startswith('dag_encoder'):
                        return 'dag'
                    if n.startswith('rnn'):
                        return 'rnn'
                    if n.startswith('act.action_out'):
                        return 'actor_head'
                    if 'p12_meta_head' in n:
                        return 'p12_meta'
                    if 'heft_residual' in n:
                        return 'residual'
                    return 'other'
                for _n, _p in self.policy.actor.named_parameters():
                    if _p.grad is None:
                        continue
                    _groups[_gname(_n)] += float(_p.grad.detach().pow(2).sum().item())
                self._last_residual_grads = _rg
                self._last_p12_module_grads = {k: (v ** 0.5) for k, v in _groups.items()}
            if self._use_max_grad_norm:
                actor_grad_norm = nn.utils.clip_grad_norm_(self.policy.actor.parameters(), self.max_grad_norm)
            else:
                actor_grad_norm = get_gard_norm(self.policy.actor.parameters())
            self.policy.actor_optimizer.step()
        else:
            actor_grad_norm = 0.0
            # Sparse decision masks can skip many actor steps; without detaching,
            # evaluate_actions' actor DAGEncoder graph stays alive via returned
            # tensors and CUDA memory grows until OOM across PPO minibatches.
            policy_loss = policy_loss.detach()
            dist_entropy = dist_entropy.detach()
            imp_weights = imp_weights.detach()
            # Drop remaining locals that still reference the actor forward graph
            # (action_log_probs / surrogates / entropy_term). Semantics unchanged:
            # we already skipped the actor optimizer step.
            try:
                del action_log_probs, surr1, surr2, entropy_term
            except NameError:
                pass

        # critic update
        value_loss = self.cal_value_loss(values, value_preds_batch, return_batch, active_masks_batch)

        self.policy.critic_optimizer.zero_grad()

        (value_loss * self.value_loss_coef).backward()

        if self._use_max_grad_norm:
            critic_grad_norm = nn.utils.clip_grad_norm_(self.policy.critic.parameters(), self.max_grad_norm)
        else:
            critic_grad_norm = get_gard_norm(self.policy.critic.parameters())

        self.policy.critic_optimizer.step()

        if hasattr(self.policy.actor, '_last_masked_logits'):
            self.policy.actor._last_masked_logits = None
        if hasattr(self.policy.actor, 'act') and hasattr(self.policy.actor.act, '_last_masked_logits'):
            self.policy.actor.act._last_masked_logits = None
        return value_loss, critic_grad_norm, policy_loss, dist_entropy, actor_grad_norm, imp_weights

    def train(self, buffer, update_actor=True):
        """
        Perform a training update using minibatch GD.
        :param buffer: (SharedReplayBuffer) buffer containing training data.
        :param update_actor: (bool) whether to update actor network.

        :return train_info: (dict) contains information regarding training update (e.g. loss, grad norms, etc).
        """
        if self._use_popart or self._use_valuenorm:
            advantages = buffer.returns[:-1] - self.value_normalizer.denormalize(buffer.value_preds[:-1])
        else:
            advantages = buffer.returns[:-1] - buffer.value_preds[:-1]
        advantages_copy = advantages.copy()
        advantages_copy[buffer.active_masks[:-1] == 0.0] = np.nan
        mean_advantages = np.nanmean(advantages_copy)
        std_advantages = np.nanstd(advantages_copy)
        advantages = (advantages - mean_advantages) / (std_advantages + 1e-5)
        _raw_adv_stats = {'raw_adv_mean': float(mean_advantages), 'raw_adv_std': float(std_advantages)}
        

        train_info = {}

        train_info['value_loss'] = 0
        train_info['policy_loss'] = 0
        train_info['dist_entropy'] = 0
        train_info['eft_kl'] = 0
        train_info['actor_grad_norm'] = 0
        train_info['critic_grad_norm'] = 0
        train_info['ratio'] = 0

        # H-DAS revision (R1-4): ask the buffer to also yield the stored GRC
        # region slots so minibatch re-evaluation uses the rollout grouping.
        buffer._yield_critic_extra = True
        for _ in range(self.ppo_epoch):
            if self._use_recurrent_policy:
                data_generator = buffer.recurrent_generator(advantages, self.num_mini_batch, self.data_chunk_length)
            elif self._use_naive_recurrent:
                data_generator = buffer.naive_recurrent_generator(advantages, self.num_mini_batch)
            else:
                data_generator = buffer.feed_forward_generator(advantages, self.num_mini_batch)

            for sample in data_generator:

                value_loss, critic_grad_norm, policy_loss, dist_entropy, actor_grad_norm, imp_weights \
                    = self.ppo_update(sample, update_actor)

                train_info['value_loss'] += value_loss.item()
                train_info['policy_loss'] += policy_loss.item()
                train_info['dist_entropy'] += dist_entropy.item()
                if torch.is_tensor(actor_grad_norm):
                    train_info['actor_grad_norm'] += float(actor_grad_norm.item())
                else:
                    train_info['actor_grad_norm'] += float(actor_grad_norm)
                if torch.is_tensor(critic_grad_norm):
                    train_info['critic_grad_norm'] += float(critic_grad_norm.item())
                else:
                    train_info['critic_grad_norm'] += float(critic_grad_norm)
                train_info['ratio'] += float(imp_weights.mean().item())
                train_info['eft_kl'] += float(getattr(self, '_last_eft_kl', 0.0) or 0.0)
                for _k, _v in getattr(self, '_p2_last_diag', {}).items():
                    train_info[_k] = train_info.get(_k, 0.0) + _v
                _rg = getattr(self, '_last_residual_grads', None)
                if _rg:
                    for _n, _g in _rg.items():
                        if _g is None:
                            continue
                        _key = 'residual_grad_' + _n.replace('.', '_')
                        train_info[_key] = train_info.get(_key, 0.0) + float(_g)
                _pg = getattr(self, '_last_p12_module_grads', None)
                if _pg:
                    for _n, _g in _pg.items():
                        train_info['p12_grad_' + _n] = train_info.get('p12_grad_' + _n, 0.0) + float(_g)
                if self._p1_actor_decision_mask:
                    self._p1_decision_stats['policy_loss_sum'] += float(policy_loss.item())
                    self._p1_decision_stats['entropy_sum'] += float(dist_entropy.item())
                    if torch.is_tensor(actor_grad_norm):
                        self._p1_decision_stats['actor_grad_sum'] += float(actor_grad_norm.item())
                    else:
                        self._p1_decision_stats['actor_grad_sum'] += float(actor_grad_norm)

        num_updates = self.ppo_epoch * self.num_mini_batch

        for k in train_info.keys():
            train_info[k] /= num_updates
        train_info.update(_raw_adv_stats)
 
        return train_info

    def prep_training(self):
        self.policy.actor.train()
        self.policy.critic.train()

    def prep_rollout(self):
        self.policy.actor.eval()
        self.policy.critic.eval()
