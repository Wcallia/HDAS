# Actor consistency revision, 2026-10-24

Each agent buffer stores detached raw inputs at each time/environment index:
alpha_cloud, critical/compute flags, padded node features, adjacency, edge data,
valid-node mask. Existing available_actions and GRU states remain aligned. All
three generators use the same flattened sample indices for actor context; PPO
and the sequential-agent factor recomputation both receive it.

DAG padding is 20 nodes, with an explicit error above the limit. Each batch row
has its own graph; graph attention is vectorized over independent leading batch
dimensions. Padding cannot send messages to valid nodes or enter graph pooling.
An absent graph bypasses fusion. This stores roughly 3.8 KB per agent/env/step
for graph tensors, trading memory for reproducible inputs and batched execution.

The old actor fed [batch,1,hidden] to sequence-first attention. Minibatch rows
therefore attended to each other although rollout had one row. It now uses
[1,batch,hidden]. This preserves the single-token rollout interpretation, but
does NOT establish meaningful token selection by this actor block: its sequence
length is one. Critic cross-agent attention still has N tokens. --no_attention
now bypasses both actor and critic attention (previously only critic).

Attention/GAT dropout is zero during BOTH collection and PPO updates. Training
still has gradients and optimizer steps; dropout is not appropriate here unless
its random state becomes part of the behavior-policy likelihood definition.
The critic attention dropout is also zero so train-mode V matches rollout V.

Discrete evaluate_actions now applies the same logit modulation before the same
mask as forward. Scalar/batched modulation is normalized to [B,1]. This fixes the
otherwise unused transform and cloud-column broadcasting. Meta alpha is stored
as a conditioning input; PPO does not differentiate through the meta controller.

Multiple rollout envs use in-process ShareDummyVecEnv so their live graph and
region snapshots are available. This sacrifices subprocess parallelism; it does
not claim independent RNG streams or paired exogenous traces across policies.

Validation: tools/check_actor_consistency.py uses two envs, 30 steps, five cases,
all three generators, train/eval modes, per-step bootstrap, and an actual PPO
update. It checks nonzero GAT/fusion/regional parameter changes when present.
Tolerance is 1e-5. Results/logs are outside this repository in
../../revision_logs_20261024/actor_consistency.{json,log}.
