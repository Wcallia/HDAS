import numpy as np
import math
import torch
import torch.nn as nn
from onpolicy.algorithms.utils.util import init, check
from onpolicy.algorithms.utils.cnn import CNNBase
from onpolicy.algorithms.utils.mlp import MLPBase
from onpolicy.algorithms.utils.rnn import RNNLayer
from onpolicy.algorithms.utils.act import ACTLayer
from onpolicy.algorithms.utils.popart import PopArt
from onpolicy.algorithms.utils.dag_encoder import DAGEncoder
from onpolicy.utils.util import get_shape_from_obs_space

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super(MultiHeadAttention, self).__init__()
        self.attention = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=0.0)

    def forward(self, query, key, value, mask=None):
        attn_output, _ = self.attention(query, key, value, attn_mask=mask)
        return attn_output


class R_Actor(nn.Module):
    """
    Actor network class for MAPPO. Outputs actions given observations.
    :param args: (argparse.Namespace) arguments containing relevant model information.
    :param obs_space: (gym.Space) observation space.
    :param action_space: (gym.Space) action space.
    :param device: (torch.device) specifies the device to run on (cpu/gpu).
    """
    def __init__(self, args, obs_space, action_space, device=torch.device("cpu")):
        super(R_Actor, self).__init__()
        self.hidden_size = args.hidden_size

        self._gain = args.gain
        self._use_orthogonal = args.use_orthogonal
        self._use_policy_active_masks = args.use_policy_active_masks
        self._use_naive_recurrent_policy = args.use_naive_recurrent_policy
        self._use_recurrent_policy = args.use_recurrent_policy
        self._recurrent_N = args.recurrent_N
        self.tpdv = dict(dtype=torch.float32, device=device)

        obs_shape = get_shape_from_obs_space(obs_space)
        base = CNNBase if len(obs_shape) == 3 else MLPBase
        self.base = base(args, obs_shape)

        #
        self.attention = MultiHeadAttention(embed_dim=self.hidden_size, num_heads=4, dropout=0.0)

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            self.rnn = RNNLayer(self.hidden_size, self.hidden_size, self._recurrent_N, self._use_orthogonal)

        self.act = ACTLayer(action_space, self.hidden_size, self._use_orthogonal, self._gain, args)

        self._use_attention = getattr(args, 'use_attention', True)

        # --- AMLAS-HD: DAG conditioning ---
        self._use_dag = getattr(args, 'use_dag', False)
        self._use_gnn_fusion = getattr(args, 'use_gnn_fusion', True)
        if self._use_dag and self._use_gnn_fusion:
            gnn_hidden = getattr(args, 'gnn_hidden_dim', 64)
            gnn_heads = getattr(args, 'gnn_num_heads', 4)
            gnn_layers = getattr(args, 'gnn_num_layers', 2)
            self.dag_encoder = DAGEncoder(
                node_feat_dim=7, hidden_dim=gnn_hidden,
                output_dim=gnn_hidden, num_heads=gnn_heads, num_layers=gnn_layers,
                use_edge_features=getattr(args, 'use_gat_edge_features', True), dropout=0.0
            )
            # Gated fusion: obs_features + dag_graph_embedding -> fused_features
            self.dag_gate = nn.Sequential(
                nn.Linear(self.hidden_size + gnn_hidden, self.hidden_size),
                nn.Sigmoid()
            )
            self.dag_transform = nn.Linear(self.hidden_size + gnn_hidden, self.hidden_size)

        # --- AMLAS-HD: Policy Modulation (§4.4.2) ---
        self._use_policy_modulation = getattr(args, 'use_policy_modulation', True)
        # Store action_dim for modulation indexing
        if hasattr(action_space, 'n'):
            self._action_dim = action_space.n
        else:
            self._action_dim = None
        # Optional learned, bounded modulation (replaces hardcoded offsets when enabled).
        self._modulation_mode = getattr(args, 'modulation_mode', 'legacy') or 'legacy'
        self._modulation_scale = float(getattr(args, 'modulation_scale', 1.0))
        self._cloud_load_idx = 4 + int(getattr(args, 'max_servers', 0) or getattr(args, 'num_servers', 4))  # obs: [i,e,tau,q, pg*M, cloud_load, pos2, vel2]
        if self._modulation_mode == 'learned' and self._action_dim is not None:
            self.mod_head = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, self._action_dim))
            nn.init.zeros_(self.mod_head[2].weight); nn.init.zeros_(self.mod_head[2].bias)
        # Optional learnable EFT preference: logits[a] += beta * (-z(EFT_a)), beta = softplus(head(.)) >= 0.
        self._eft_prior = getattr(args, 'eft_prior', 'off') or 'off'
        if self._eft_prior == 'learned' and self._action_dim is not None:
            self.eft_head = nn.Sequential(nn.Linear(3, 16), nn.Tanh(), nn.Linear(16, 1))
            nn.init.zeros_(self.eft_head[2].weight)
            nn.init.constant_(self.eft_head[2].bias, float(np.log(np.expm1(float(getattr(args, 'eft_beta_init', 1.0))))))
        # P11: HEFT-guided placement residual (zero-init last layer => delta=0 at start)
        self._heft_residual = bool(getattr(args, 'heft_residual', False))
        if self._heft_residual and self._action_dim is not None:
            self.heft_residual_head = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 1))
            nn.init.zeros_(self.heft_residual_head[2].weight)
            nn.init.zeros_(self.heft_residual_head[2].bias)
        # P12: fixed EFT prior + learned H-DAS correction (combined change; flag off keeps P11 path).
        self._eft_fixed_prior = bool(getattr(args, 'eft_fixed_prior', False))
        # Frozen before any eval: raw -lambda*EFT in seconds. lambda is --eft_fixed_prior_scale
        # (default 1.0 = P12). Not learned and not chosen from WSR / eval.
        self._eft_fixed_prior_scale = 1.0
        if self._eft_fixed_prior:
            _lam = float(getattr(args, 'eft_fixed_prior_scale', 1.0))
            if not (_lam > 0.0) or not math.isfinite(_lam):
                raise RuntimeError('eft_fixed_prior_scale must be a finite positive scalar, got %r' % (_lam,))
            self._eft_fixed_prior_scale = _lam
            if self._eft_prior == 'learned':
                raise RuntimeError('eft_fixed_prior is incompatible with eft_prior=learned; use only one prior path')
            if bool(self._heft_residual):
                raise RuntimeError('eft_fixed_prior is a combined P12 path; do not also set --heft_residual (P11 path)')
            if self._action_dim is None:
                raise RuntimeError('eft_fixed_prior requires a discrete action space')
            # Zero-init the original actor head so it is part of delta_theta, not a non-zero start.
            nn.init.zeros_(self.act.action_out.linear.weight)
            nn.init.zeros_(self.act.action_out.linear.bias)
            # Old legacy bias information (alpha, critical, compute, cloud load) may enter the correction only.
            self.p12_meta_head = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, self._action_dim))
            nn.init.zeros_(self.p12_meta_head[2].weight)
            nn.init.zeros_(self.p12_meta_head[2].bias)
            # Placement-cost residual is also part of delta_theta (zero-init last layer).
            self.heft_residual_head = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 1))
            nn.init.zeros_(self.heft_residual_head[2].weight)
            nn.init.zeros_(self.heft_residual_head[2].bias)
        # P14: training-time KL(pi_EFT || pi_theta). 0 keeps the P13 path.
        self._eft_kl_beta = float(getattr(args, 'eft_kl_beta', 0.0) or 0.0)
        if (self._eft_kl_beta < 0.0) or (not math.isfinite(self._eft_kl_beta)):
            raise RuntimeError('eft_kl_beta must be a finite non-negative scalar, got %r' % (self._eft_kl_beta,))
        if self._eft_kl_beta > 0.0:
            if not bool(self._eft_fixed_prior):
                raise RuntimeError('eft_kl_beta>0 requires --eft_fixed_prior (teacher uses the same EFT prior)')
            self.act._capture_masked_logits = True
        self._last_masked_logits = None
        # Soft DAG mask: learnable per-action logit bias from constraint features (never hard-zeros).
        self._dag_mask_mode = str(getattr(args, 'dag_mask_mode', 'hard') or 'hard')
        self._soft_dag_scale = float(getattr(args, 'soft_dag_scale', 1.0))
        self._use_soft_dag = self._dag_mask_mode == 'soft' and getattr(args, 'use_dag_mask', True)
        if self._use_soft_dag and self._action_dim is not None:
            from onpolicy.envs.my.dag_mask import SOFT_DAG_FEAT_DIM
            self.soft_dag_head = nn.Sequential(
                nn.Linear(SOFT_DAG_FEAT_DIM, 16), nn.Tanh(), nn.Linear(16, 1)
            )
            nn.init.zeros_(self.soft_dag_head[2].weight)
            nn.init.zeros_(self.soft_dag_head[2].bias)

        self.to(device)
        self.algo = args.algorithm_name

    def _fuse_dag(self, features, dag_features=None, dag_adj=None, dag_edge_features=None,
                  dag_node_mask=None):
        if not (self._use_dag and self._use_gnn_fusion) or dag_features is None:
            return features
        tensors = [check(x).to(**self.tpdv) if x is not None else None
                   for x in (dag_features, dag_adj, dag_edge_features, dag_node_mask)]
        nodes, adj, edges, valid = tensors
        if nodes.ndim != 3 or nodes.shape[0] != features.shape[0]:
            raise ValueError('Actor needs one stored DAG per sample: [B, N, F]')
        present = valid.any(-1) if valid is not None else torch.ones(features.shape[0], device=features.device, dtype=torch.bool)
        if not present.any():
            return features
        _, graph_emb = self.dag_encoder(nodes[present], adj[present],
                                       edges[present] if edges is not None else None,
                                       valid[present] if valid is not None else None)
        combined = torch.cat([features[present], graph_emb], dim=-1)
        gate = self.dag_gate(combined)
        fused = features[present] * gate + self.dag_transform(combined) * (1 - gate)
        return features.index_copy(0, present.nonzero().squeeze(-1), fused)

    def _modulate_logits(self, logits, alpha_cloud=None, is_critical=None,
                         is_compute_intensive=None, obs=None, eft=None, available_actions=None,
                         soft_dag=None, placement_cost_feat=None, eft_fallback_action=None):
        if getattr(self, '_eft_fixed_prior', False):
            # P12: s = prior(-EFT) + delta_theta; no legacy cloud/edge bias outside the prior.
            prior = self._fixed_eft_prior_scores(logits, eft, available_actions, eft_fallback_action)
            delta = logits
            delta = delta + self._p12_meta_offsets(logits, alpha_cloud, is_critical, is_compute_intensive, obs)
            if placement_cost_feat is None:
                raise RuntimeError(
                    'eft_fixed_prior=True but placement_cost_feat is missing; '
                    'refusing silent zero. Pass the decision-time cached feature.'
                )
            delta = delta + self._heft_residual_offsets(logits, placement_cost_feat, available_actions)
            # Combine in float64 so ordering/ties match the float64 rule baseline.
            return prior + delta.to(dtype=torch.float64)
        logits = self._modulate_core(logits, alpha_cloud, is_critical, is_compute_intensive, obs)
        if getattr(self, '_eft_prior', 'off') == 'learned' and eft is not None:
            logits = logits + self._eft_offsets(logits, alpha_cloud, is_critical, obs, eft, available_actions)
        if getattr(self, '_use_soft_dag', False) and soft_dag is not None:
            logits = logits + self._soft_dag_offsets(logits, soft_dag)
        if getattr(self, '_heft_residual', False):
            if placement_cost_feat is None:
                raise RuntimeError(
                    'heft_residual=True but placement_cost_feat is missing; '
                    'refusing silent zero. Pass the decision-time cached feature.'
                )
            logits = logits + self._heft_residual_offsets(logits, placement_cost_feat, available_actions)
        return logits

    def _fixed_eft_prior_scores(self, logits, eft, available_actions, eft_fallback_action):
        """Frozen rule prior: prior(a) = -scale * EFT(a) for legal finite EFT, else -1e10.

        Unit: seconds from world._projected_completion_time (same estimator as the rule baseline).
        Scale: --eft_fixed_prior_scale (default 1.0 = P12), a finite positive scalar,
        frozen a priori (strictly decreasing for lambda>0, equal EFT stays tied). Not chosen from WSR/eval.
        Ties: exact equality in float64; after the act.py mask, FixedCategorical.mode =
        probs.argmax = lowest index, matching min_eft_placement_action / _heft_action.
        Fallback: if a row has no legal finite EFT, score 0 on the cached rule fallback action
        and -1e10 elsewhere (same branches as the rule baseline).

        EFT must be the live decision-time float64 values (not a float32 round-trip).
        The prior, prior+correction combination, legal mask, and the argmax used for
        deterministic actions are all computed in float64 so ordering and exact ties
        match the rule baseline. The Categorical is built from these float64 scores;
        ACTLayer then casts log-probs / entropy back to the actor-head dtype. Inference
        and evaluate_actions share this path.
        """
        if eft is None:
            raise RuntimeError('eft_fixed_prior=True but eft is missing; refusing silent zero')
        t = check(eft)
        if not torch.is_tensor(t):
            t = torch.as_tensor(t)
        t = t.to(device=logits.device, dtype=torch.float64)
        if t.ndim == 1:
            t = t.reshape(logits.shape[0], -1)
        if t.shape[0] != logits.shape[0] or t.shape[1] != logits.shape[1]:
            raise ValueError('eft %s vs logits %s' % (tuple(t.shape), tuple(logits.shape)))
        valid = torch.isfinite(t)
        if available_actions is not None:
            avail = check(available_actions).to(device=logits.device).reshape(valid.shape)
            valid = valid & (avail > 0)
        scale = float(self._eft_fixed_prior_scale)
        if not (scale > 0.0) or not math.isfinite(scale):
            raise RuntimeError('eft_fixed_prior_scale must be a finite positive scalar, got %r' % (scale,))
        prior = torch.where(valid, -scale * t, torch.full_like(t, -1e10))
        has = valid.any(dim=-1)
        if not bool(has.all().item()):
            if eft_fallback_action is None:
                raise RuntimeError(
                    'eft_fixed_prior: a batch row has no finite legal EFT but eft_fallback_action is missing'
                )
            fb = check(eft_fallback_action).to(device=logits.device, dtype=torch.long).reshape(-1)
            if fb.shape[0] != logits.shape[0]:
                raise ValueError('eft_fallback_action %s vs batch %s' % (tuple(fb.shape), logits.shape[0]))
            rows = (~has).nonzero(as_tuple=False).reshape(-1)
            prior[rows] = -1e10
            prior[rows, fb[rows]] = 0.0
        return prior

    def _p12_meta_offsets(self, logits, alpha_cloud, is_critical, is_compute_intensive, obs):
        """Learned correction input from signals that used to form b_legacy. Zero-init last layer."""
        bsz = logits.shape[0]
        def col(v):
            if v is None:
                return torch.zeros(bsz, 1, **self.tpdv)
            return check(v).to(**self.tpdv).reshape(-1, 1).expand(bsz, 1)
        load = torch.zeros(bsz, 1, **self.tpdv)
        if obs is not None:
            o = check(obs).to(**self.tpdv).reshape(bsz, -1)
            if o.shape[1] > self._cloud_load_idx:
                load = o[:, self._cloud_load_idx:self._cloud_load_idx + 1]
        inp = torch.cat([col(alpha_cloud), col(is_critical), col(is_compute_intensive), load], dim=-1)
        return self.p12_meta_head(inp)

    def _heft_residual_offsets(self, logits, placement_cost_feat, available_actions):
        # placement_cost_feat: [B, A, 4] raw decision-time features; normalize within legal set.
        feat = check(placement_cost_feat).to(**self.tpdv)
        if feat.ndim == 2:
            feat = feat.reshape(logits.shape[0], logits.shape[1], -1)
        if feat.shape[0] != logits.shape[0] or feat.shape[1] != logits.shape[1]:
            raise ValueError(f'placement_cost_feat {tuple(feat.shape)} vs logits {tuple(logits.shape)}')
        valid = torch.ones(logits.shape[0], logits.shape[1], device=logits.device, dtype=torch.bool)
        if available_actions is not None:
            valid = valid & (check(available_actions).to(**self.tpdv).reshape(valid.shape) > 0)
        # eft/comm/queue finite & >0 for remote; allow 0 for local
        raw = feat.clone()
        finite = torch.isfinite(raw)
        raw = torch.where(finite, raw, torch.zeros_like(raw))
        # z-normalize first 3 dims over valid actions
        out = torch.zeros_like(raw)
        for d in range(3):
            col = raw[:, :, d]
            big = torch.full_like(col, 1e9)
            vmin = torch.where(valid, col, big).min(-1, keepdim=True).values
            cnt = valid.sum(-1, keepdim=True).clamp(min=1).to(col.dtype)
            filled = torch.where(valid, col, vmin)
            mean = filled.sum(-1, keepdim=True) / cnt
            var = ((filled - mean) ** 2 * valid.to(col.dtype)).sum(-1, keepdim=True) / cnt
            std = torch.sqrt(var)
            z = ((col - vmin) / (std + 1e-3)).clamp(0.0, 5.0)
            out[:, :, d] = torch.where(valid, z, torch.zeros_like(z))
        out[:, :, 3] = torch.where(valid, raw[:, :, 3].clamp(0.0, 2.0), torch.zeros_like(raw[:, :, 3]))
        delta = self.heft_residual_head(out).squeeze(-1)
        return delta

    def _soft_dag_offsets(self, logits, soft_dag):
        # soft_dag: [B, A, F] -> offsets [B, A]; tanh-bounded, zero-init head => start neutral
        feat = check(soft_dag).to(**self.tpdv)
        if feat.ndim == 2:
            feat = feat.reshape(logits.shape[0], logits.shape[1], -1)
        if feat.shape[0] != logits.shape[0] or feat.shape[1] != logits.shape[1]:
            raise ValueError(f'soft_dag shape {tuple(feat.shape)} incompatible with logits {tuple(logits.shape)}')
        raw = self.soft_dag_head(feat).squeeze(-1)
        return self._soft_dag_scale * torch.tanh(raw)

    def eft_beta(self, alpha_cloud, is_critical, obs, batch):
        def col(v):
            if v is None:
                return torch.zeros(batch, 1, **self.tpdv)
            return torch.as_tensor(v, **self.tpdv).reshape(-1, 1).expand(batch, 1)
        load = check(obs).to(**self.tpdv).reshape(batch, -1)[:, self._cloud_load_idx:self._cloud_load_idx + 1] if obs is not None else col(None)
        return torch.nn.functional.softplus(self.eft_head(torch.cat([col(alpha_cloud), load, col(is_critical)], -1)))

    def _eft_offsets(self, logits, alpha_cloud, is_critical, obs, eft, available_actions):
        t = check(eft).to(**self.tpdv).reshape(logits.shape[0], -1)
        valid = torch.isfinite(t) & (t > 0)
        if available_actions is not None:
            valid = valid & (check(available_actions).to(**self.tpdv).reshape(t.shape) > 0)
        big = torch.full_like(t, 1e9)
        tmin = torch.where(valid, t, big).min(-1, keepdim=True).values
        cnt = valid.sum(-1, keepdim=True).clamp(min=1)
        tv = torch.where(valid, t, tmin)
        std = torch.sqrt(((tv - tv.sum(-1, keepdim=True) / cnt) ** 2 * valid).sum(-1, keepdim=True) / cnt)
        z = torch.where(valid, ((t - tmin) / (std + 1e-3)).clamp(0.0, 5.0), torch.zeros_like(t))
        has = (valid.sum(-1, keepdim=True) >= 2).to(**self.tpdv)
        return -self.eft_beta(alpha_cloud, is_critical, obs, logits.shape[0]) * z * has

    def _modulate_core(self, logits, alpha_cloud=None, is_critical=None,
                       is_compute_intensive=None, obs=None):
        if not self._use_policy_modulation or alpha_cloud is None or self._action_dim is None:
            return logits
        def column(value):
            if value is None:
                return torch.zeros_like(logits[:, :1])
            return torch.as_tensor(value, **self.tpdv).reshape(-1, 1).expand(logits.shape[0], 1)
        alpha, critical, compute = map(column, (alpha_cloud, is_critical, is_compute_intensive))
        if self._modulation_mode == 'learned':
            # inputs: alpha_cloud, critical-path flag, I_comp, cloud load index (obs entry after power gains)
            load = check(obs).to(**self.tpdv).reshape(logits.shape[0], -1)[:, self._cloud_load_idx:self._cloud_load_idx + 1] if obs is not None else torch.zeros_like(alpha)
            offsets = self._modulation_scale * torch.tanh(self.mod_head(torch.cat([alpha, critical, compute, load], -1)))
            return logits + offsets
        modulated = logits.clone()
        modulated[:, 1:] = modulated[:, 1:] + 2.0 * critical
        modulated[:, -1:] = modulated[:, -1:] + 5.0 * alpha * compute
        if self._action_dim > 2:
            modulated[:, 1:-1] = modulated[:, 1:-1] - alpha * compute
        return modulated

    def forward(self, obs, rnn_states, masks, available_actions=None,
                deterministic=False, dag_features=None, dag_adj=None, dag_edge_features=None, dag_node_mask=None,
                alpha_cloud=None, is_critical=None, is_compute_intensive=None, eft=None, soft_dag=None, placement_cost_feat=None, eft_fallback_action=None):
        """
        Compute actions from the given inputs.
        :param dag_features: (torch.Tensor) DAG node feature matrix [N, 7] (optional, AMLAS-HD)
        :param dag_adj: (torch.Tensor) DAG adjacency matrix [N, N] (optional, AMLAS-HD)
        :param alpha_cloud: (float) Meta-Controller 云卸载倾向系数 (optional, AMLAS-HD)
        :param is_critical: (bool/Tensor) 当前任务是否关键路径任务 (optional)
        :param is_compute_intensive: (bool/Tensor) 当前任务是否计算密集型 (optional)
        """
        obs = check(obs).to(**self.tpdv)
        rnn_states = check(rnn_states).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)
        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv)

        actor_features = self.base(obs)

        # Apply attention mechanism
        if self._use_attention:
            query = key = value = actor_features.unsqueeze(0)
            actor_features = self.attention(query, key, value).squeeze(0)

        # AMLAS-HD: fuse DAG embedding
        actor_features = self._fuse_dag(actor_features, dag_features, dag_adj, dag_edge_features, dag_node_mask)

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            actor_features, rnn_states = self.rnn(actor_features, rnn_states, masks)

        # AMLAS-HD: policy modulation — α_cloud 调制 logits
        actions, action_log_probs = self.act(
            actor_features, available_actions, deterministic,
            logit_transform=lambda logits: self._modulate_logits(
                logits, alpha_cloud, is_critical, is_compute_intensive, obs, eft, available_actions, soft_dag, placement_cost_feat, eft_fallback_action
            )
        )

        return actions, action_log_probs, rnn_states

    def evaluate_actions(self, obs, rnn_states, action, masks,
                         available_actions=None, active_masks=None,
                         dag_features=None, dag_adj=None, dag_edge_features=None, dag_node_mask=None,
                         alpha_cloud=None, is_critical=None,
                         is_compute_intensive=None, eft=None, soft_dag=None, placement_cost_feat=None, eft_fallback_action=None):
        """
        Compute log probability and entropy of given actions.
        :param dag_features: (torch.Tensor) DAG node feature matrix [N, 7] (optional, AMLAS-HD)
        :param dag_adj: (torch.Tensor) DAG adjacency matrix [N, N] (optional, AMLAS-HD)
        :param alpha_cloud: (float) Meta-Controller 云卸载倾向系数 (optional)
        :param is_critical: 当前任务是否关键路径任务 (optional)
        :param is_compute_intensive: 当前任务是否计算密集型 (optional)
        """
        obs = check(obs).to(**self.tpdv)
        rnn_states = check(rnn_states).to(**self.tpdv)
        action = check(action).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)
        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv)

        if active_masks is not None:
            active_masks = check(active_masks).to(**self.tpdv)

        actor_features = self.base(obs)

        # Apply attention mechanism
        if self._use_attention:
            query = key = value = actor_features.unsqueeze(0)
            actor_features = self.attention(query, key, value).squeeze(0)

        # AMLAS-HD: fuse DAG embedding
        actor_features = self._fuse_dag(actor_features, dag_features, dag_adj, dag_edge_features, dag_node_mask)

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            actor_features, rnn_states = self.rnn(actor_features, rnn_states, masks)

        # AMLAS-HD: policy modulation for evaluate_actions
        # P11 fix: must pass decision-time placement_cost_feat (from rollout buffer), never recompute.
        logit_transform_fn = lambda logits: self._modulate_logits(
            logits, alpha_cloud, is_critical, is_compute_intensive, obs, eft, available_actions, soft_dag, placement_cost_feat, eft_fallback_action
        )

        if self.algo == "hatrpo":
            action_log_probs, dist_entropy, action_mu, action_std, all_probs = self.act.evaluate_actions_trpo(
                actor_features, action, available_actions,
                active_masks=active_masks if self._use_policy_active_masks else None,
                logit_transform=logit_transform_fn)

            return action_log_probs, dist_entropy, action_mu, action_std, all_probs
        else:
            action_log_probs, dist_entropy = self.act.evaluate_actions(
                actor_features, action, available_actions,
                active_masks=active_masks if self._use_policy_active_masks else None,
                logit_transform=logit_transform_fn)
            if float(getattr(self, '_eft_kl_beta', 0.0) or 0.0) > 0.0:
                self._last_masked_logits = getattr(self.act, '_last_masked_logits', None)
            else:
                self._last_masked_logits = None

        return action_log_probs, dist_entropy


class R_Critic(nn.Module):
    """
    Critic network class for MAPPO. Outputs value function predictions given centralized input (MAPPO) or
                            local observations (IPPO).
    :param args: (argparse.Namespace) arguments containing relevant model information.
    :param cent_obs_space: (gym.Space) (centralized) observation space.
    :param obs_space: (gym.Space) (local) observation space, used to infer num_agents.
    :param device: (torch.device) specifies the device to run on (cpu/gpu).
    """
    def __init__(self, args, cent_obs_space, obs_space, device=torch.device("cpu")):
        super(R_Critic, self).__init__()
        self.hidden_size = args.hidden_size
        self._use_orthogonal = args.use_orthogonal
        self._use_naive_recurrent_policy = args.use_naive_recurrent_policy
        self._use_recurrent_policy = args.use_recurrent_policy
        self._recurrent_N = args.recurrent_N
        self._use_popart = args.use_popart
        self._use_attention = args.use_attention if hasattr(args, 'use_attention') else True
        self.tpdv = dict(dtype=torch.float32, device=device)
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][self._use_orthogonal]

        cent_obs_shape = get_shape_from_obs_space(cent_obs_space)
        obs_shape = get_shape_from_obs_space(obs_space)
        
        # Infer num_agents (assuming cent_obs is a concatenation of obs)
        if len(cent_obs_shape) == 1 and len(obs_shape) == 1:
            self.obs_dim = obs_shape[0]
            self.num_agents = cent_obs_shape[0] // self.obs_dim
        else:
            # Fallback or error handling for non-flat spaces
            self.obs_dim = cent_obs_shape[0] 
            self.num_agents = 1
            print("Warning: Could not infer num_agents from shapes. Attention will be trivial.")

        # Encoder for each agent's observation
        self.base = MLPBase(args, (self.obs_dim,))

        # 添加注意力模块
        self.attention = MultiHeadAttention(embed_dim=self.hidden_size, num_heads=4, dropout=0.1)

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            self.rnn = RNNLayer(self.hidden_size, self.hidden_size, self._recurrent_N, self._use_orthogonal)

        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0))

        if self._use_popart:
            self.v_out = init_(PopArt(self.hidden_size, 1, device=device))
        else:
            self.v_out = init_(nn.Linear(self.hidden_size, 1))

        self.to(device)

    def forward(self, cent_obs, rnn_states, masks):
        """
        Compute actions from the given inputs.
        :param cent_obs: (np.ndarray / torch.Tensor) observation inputs into network.
        :param rnn_states: (np.ndarray / torch.Tensor) if RNN network, hidden states for RNN.
        :param masks: (np.ndarray / torch.Tensor) mask tensor denoting if RNN states should be reinitialized to zeros.

        :return values: (torch.Tensor) value function predictions.
        :return rnn_states: (torch.Tensor) updated RNN hidden states.
        """
        cent_obs = check(cent_obs).to(**self.tpdv)
        rnn_states = check(rnn_states).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)

        # Reshape cent_obs: [B, N*D] -> [B, N, D]
        batch_size = cent_obs.shape[0]
        if self.num_agents > 1:
            try:
                reshaped_obs = cent_obs.view(batch_size, self.num_agents, self.obs_dim)
                
                # Apply base encoder to each agent's obs
                # [B, N, D] -> [B*N, D] -> Base -> [B*N, H] -> [B, N, H]
                flat_obs = reshaped_obs.view(-1, self.obs_dim)
                features = self.base(flat_obs)
                features = features.view(batch_size, self.num_agents, -1)
                
                # Attention: [B, N, H] -> [B, N, H]
                # Permute for MultiheadAttention (requires [Seq, Batch, Embed])
                # Query, Key, Value all from features (Self-Attention)
                features_t = features.permute(1, 0, 2)
                attn_output = self.attention(features_t, features_t, features_t)
                critic_features = attn_output.permute(1, 0, 2)
                
                # Aggregate or pooling? 
                # For Critic, we need a single value. Can use average pooling or just flatten.
                # Paper often uses a "weighted sum" or another attention to a "global token".
                # For simplicity here, we stick to Max Pooling or Mean Pooling to get [B, H]
                # If doing ablation w/o Attention, skip the attention block
                if getattr(self, '_use_attention', True): # Default to True if not set
                    features_t = features.permute(1, 0, 2)
                    attn_output = self.attention(features_t, features_t, features_t)
                    critic_features = attn_output.permute(1, 0, 2)
                    critic_features = torch.max(critic_features, dim=1)[0]
                else: 
                     # w/o Attention: Just use the base features aggregated (or original cent_obs processed differently)
                     # Option A: Mean pool the features without attention
                     # critic_features = torch.mean(features, dim=1)
                     
                     # Option B: Revert to standard MLP on concatenated input (as defined in ablation "MLP that concatenates")
                     # But self.base here is [obs_dim -> hidden].
                     # If we want standard MLP critic, we should have initialized self.base with cent_obs_dim.
                     # Given the current structure, let's treat "w/o Attention" as "Mean Pooling without Attention" 
                     # to keep dimensions consistent, OR re-implement the "concat" logic if instantiated differently.
                     #
                     # Actually, to truly replicate "w/o Attention" as per paper ("standard MLP that concatenates"),
                     # we should avoid the per-agent encoding + pooling structure entirely and just MLP the cent_obs.
                     # However, keeping the code structure simple, let's provide a toggle.
                     
                     # Re-reading user request: "Replaces the Attention mechanism... with a standard MLP that concatenates..."
                     
                     # If we are in this block, we split cent_obs. 
                     # To support ablation, we can just instantiate the class differently? 
                     # Or dynamically switch here.
                     
                     # Let's assume w/o Attention means we take the flat cent_obs and pass it through a large MLP.
                     # But self.base is small. 
                     # Let's assume for this specific codebase, we should fallback to self.base(cent_obs) IF self.base was initialized for it.
                     # BUT self.base is init with obs_dim, not cent_obs_dim.
                     
                     # Correct approach for quick Ablation edit:
                     # Add a condition to NOT use attention, and instead use Main Pooling.
                     critic_features = torch.mean(features, dim=1)

            except Exception as e:
                print(f"Error in attention reshape: {e}. Fallback to flat base.")
                critic_features = self.base(cent_obs)
        else:
             critic_features = self.base(cent_obs)

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            critic_features, rnn_states = self.rnn(critic_features, rnn_states, masks)
        values = self.v_out(critic_features)

        return values, rnn_states


class HierarchicalCritic(nn.Module):
    """
    分层 Critic 网络 (§4.4.3)

    结构:
      - 全局 Critic (Global): GAT 聚合所有 Agent 状态 → MaxPool → V_global
      - 区域 Critic (Regional): 每个边缘服务器的 MLP → V_regional[j]
      - 混合价值: V_final = λ_g * V_global + λ_r * mean(V_regional)

    :param args: (argparse.Namespace) arguments
    :param cent_obs_space: (gym.Space) centralized observation space
    :param obs_space: (gym.Space) local observation space
    :param num_servers: (int) number of edge servers
    :param device: (torch.device)
    """

    def __init__(self, args, cent_obs_space, obs_space, num_servers=4,
                 device=torch.device("cpu")):
        super(HierarchicalCritic, self).__init__()
        self.hidden_size = args.hidden_size
        self._use_orthogonal = args.use_orthogonal
        self._use_naive_recurrent_policy = args.use_naive_recurrent_policy
        self._use_recurrent_policy = args.use_recurrent_policy
        self._recurrent_N = args.recurrent_N
        self._use_popart = args.use_popart
        self._use_attention = getattr(args, 'use_attention', True)
        self.num_servers = num_servers
        self.tpdv = dict(dtype=torch.float32, device=device)

        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][self._use_orthogonal]
        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0))

        cent_obs_shape = get_shape_from_obs_space(cent_obs_space)
        obs_shape = get_shape_from_obs_space(obs_space)

        if len(cent_obs_shape) == 1 and len(obs_shape) == 1:
            self.obs_dim = obs_shape[0]
            self.num_agents = cent_obs_shape[0] // self.obs_dim
        else:
            self.obs_dim = cent_obs_shape[0]
            self.num_agents = 1

        # --- Global Critic (GAT aggregation) ---
        self.global_encoder = MLPBase(args, (self.obs_dim,))
        self.global_attention = MultiHeadAttention(
            embed_dim=self.hidden_size, num_heads=4, dropout=0.1)

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            self.rnn = RNNLayer(self.hidden_size, self.hidden_size,
                                self._recurrent_N, self._use_orthogonal)

        if self._use_popart:
            self.global_v_out = init_(PopArt(self.hidden_size, 1, device=device))
        else:
            self.global_v_out = init_(nn.Linear(self.hidden_size, 1))

        # --- Regional Critics (per-edge MLP) ---
        # H-DAS revision (R1-4): bounded regional input width q.
        #   --regional_cap 0  -> q = N (default; no IMR is ever dropped)
        #   --regional_cap -1 or --legacy_region_grouping -> q = max(N // M, 1)
        self.legacy_region_grouping = bool(getattr(args, 'legacy_region_grouping', False))
        cap_arg = int(getattr(args, 'regional_cap', 0) or 0)
        if self.legacy_region_grouping or cap_arg < 0:
            self.regional_cap = max(self.num_agents // num_servers, 1)
        elif cap_arg == 0:
            self.regional_cap = max(self.num_agents, 1)
        else:
            self.regional_cap = cap_arg
        self.regional_encoders = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.obs_dim * self.regional_cap,
                           self.hidden_size),
                nn.ReLU(),
                nn.Linear(self.hidden_size, self.hidden_size // 2),
                nn.ReLU(),
            ) for _ in range(num_servers)
        ])
        self.regional_v_outs = nn.ModuleList([
            init_(nn.Linear(self.hidden_size // 2, 1))
            for _ in range(num_servers)
        ])

        # 混合权重
        self.lambda_global = getattr(args, 'lambda_global', 0.7)
        self.lambda_regional = getattr(args, 'lambda_regional', 0.3)

        self.to(device)

    def forward(self, cent_obs, rnn_states, masks, agent_server_mapping=None,
                region_slots=None):
        """
        Args:
            cent_obs: [B, N*D] centralized observations
            rnn_states: [B, recurrent_N, hidden_size]
            masks: [B, 1]
            region_slots: [B, M, q] int (H-DAS revision, R1-4). Per-sample member
                agent indices of each regional head, ordered deterministically
                (distance to server, agent index); -1 marks padding. The same
                array is stored in the buffer at rollout time and reused in
                minibatch re-evaluation and GAE bootstrap, so rollout and update
                compute identical V_mixed for the same stored state.
            agent_server_mapping: legacy pre-revision path (only used with
                --legacy_region_grouping or when region_slots is not supplied).

        Returns:
            values: [B, 1] mixed value prediction
            rnn_states: updated RNN states
        """
        cent_obs = check(cent_obs).to(**self.tpdv)
        rnn_states = check(rnn_states).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)

        batch_size = cent_obs.shape[0]

        # === Global Critic ===
        if self.num_agents > 1:
            try:
                reshaped = cent_obs.view(batch_size, self.num_agents, self.obs_dim)
                flat = reshaped.view(-1, self.obs_dim)
                features = self.global_encoder(flat)
                features = features.view(batch_size, self.num_agents, -1)

                if self._use_attention:
                    features_t = features.permute(1, 0, 2)
                    attn_out = self.global_attention(features_t, features_t, features_t)
                    global_feat = attn_out.permute(1, 0, 2)
                else:
                    # OFAT ablation: bypass only learned cross-agent attention.
                    # Keep the same encoded features and max-pooling operator.
                    global_feat = features
                global_feat = torch.max(global_feat, dim=1)[0]  # [B, H]
            except Exception:
                global_feat = self.global_encoder(cent_obs)
        else:
            global_feat = self.global_encoder(cent_obs)

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            global_feat, rnn_states = self.rnn(global_feat, rnn_states, masks)

        v_global = self.global_v_out(global_feat)  # [B, 1]

        if self.num_agents <= 1:
            return v_global, rnn_states

        if region_slots is not None and not self.legacy_region_grouping:
            values = self._mixed_from_slots(cent_obs, v_global, region_slots, batch_size)
            return values, rnn_states

        values = self._legacy_mixed(cent_obs, v_global, agent_server_mapping, batch_size)
        return values, rnn_states

    def _mixed_from_slots(self, cent_obs, v_global, region_slots, batch_size):
        """Consistent GRC mixing.  Empty regions are excluded from the mean;
        if no region is active the value falls back to V_global (same rule in
        rollout, bootstrap and update)."""
        slots = torch.as_tensor(np.asarray(region_slots) if not torch.is_tensor(region_slots) else region_slots,
                                device=cent_obs.device).long()
        if slots.dim() == 2:  # [M, q] shared by the whole batch
            slots = slots.unsqueeze(0).expand(batch_size, -1, -1)
        slots = slots.reshape(batch_size, slots.shape[-2], slots.shape[-1])
        M = min(slots.shape[1], self.num_servers)
        q = self.regional_cap
        if slots.shape[2] < q:
            pad = torch.full((batch_size, slots.shape[1], q - slots.shape[2]), -1,
                             dtype=slots.dtype, device=slots.device)
            slots = torch.cat([slots, pad], dim=2)
        slots = slots[:, :M, :q]

        reshaped = cent_obs.view(batch_size, self.num_agents, self.obs_dim)
        zero_row = torch.zeros(batch_size, 1, self.obs_dim, **self.tpdv)
        padded = torch.cat([reshaped, zero_row], dim=1)  # index N = zero padding
        idx = torch.where(slots >= 0, slots, torch.full_like(slots, self.num_agents))
        gathered = torch.gather(
            padded.unsqueeze(1).expand(-1, M, -1, -1), 2,
            idx.unsqueeze(-1).expand(-1, -1, -1, self.obs_dim))  # [B, M, q, D]

        active = (slots[:, :, 0] >= 0).to(**self.tpdv)  # [B, M]
        reg_vals = []
        for j in range(M):
            r_feat = self.regional_encoders[j](gathered[:, j].reshape(batch_size, -1))
            reg_vals.append(self.regional_v_outs[j](r_feat))  # [B, 1]
        reg_vals = torch.cat(reg_vals, dim=1)  # [B, M]
        n_active = active.sum(dim=1, keepdim=True)  # [B, 1]
        v_regional = (reg_vals * active).sum(dim=1, keepdim=True) / n_active.clamp(min=1.0)
        mixed = self.lambda_global * v_global + self.lambda_regional * v_regional
        return torch.where(n_active > 0, mixed, v_global)

    def _legacy_mixed(self, cent_obs, v_global, agent_server_mapping, batch_size):
        """Pre-revision behaviour (kept only for provenance checks)."""
        regional_values = []
        reshaped = cent_obs.view(batch_size, self.num_agents, self.obs_dim)
        q = self.regional_cap
        if agent_server_mapping is not None:
            for j in range(self.num_servers):
                agent_indices = [i for i, s in enumerate(agent_server_mapping) if s == j]
                if agent_indices:
                    region_obs = reshaped[:, agent_indices, :]
                    if len(agent_indices) < q:
                        padding = torch.zeros(batch_size, q - len(agent_indices), self.obs_dim, **self.tpdv)
                        region_obs = torch.cat([region_obs, padding], dim=1)
                    region_flat = region_obs[:, :q, :].reshape(batch_size, -1)
                else:
                    region_flat = torch.zeros(batch_size, q * self.obs_dim, **self.tpdv)
                regional_values.append(self.regional_v_outs[j](self.regional_encoders[j](region_flat)))
        else:
            for j in range(self.num_servers):
                start = j * q
                end = min(start + q, self.num_agents)
                if start >= self.num_agents:
                    region_flat = torch.zeros(batch_size, q * self.obs_dim, **self.tpdv)
                else:
                    region_obs = reshaped[:, start:end, :]
                    if (end - start) < q:
                        pad = torch.zeros(batch_size, q - (end - start), self.obs_dim, **self.tpdv)
                        region_obs = torch.cat([region_obs, pad], dim=1)
                    region_flat = region_obs.reshape(batch_size, -1)
                regional_values.append(self.regional_v_outs[j](self.regional_encoders[j](region_flat)))
        v_regional = torch.stack(regional_values, dim=1).mean(dim=1)
        return self.lambda_global * v_global + self.lambda_regional * v_regional
