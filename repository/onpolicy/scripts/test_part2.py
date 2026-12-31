"""Part 2 smoke test: DAG encoder, hierarchical Actor"""
import sys
import os
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

import torch
import numpy as np

print("=" * 60)
print("Part 2 Smoke Test")
print("=" * 60)

# --- Test 1: GAT Layer ---
print("\n[1] GATLayer")
from onpolicy.algorithms.utils.dag_encoder import GATLayer
gat = GATLayer(in_features=16, out_features=8, num_heads=4)
x = torch.randn(5, 16)
adj = torch.tensor([
    [1, 1, 0, 0, 0],
    [0, 1, 1, 0, 0],
    [0, 0, 1, 1, 0],
    [0, 0, 0, 1, 1],
    [0, 0, 0, 0, 1],
], dtype=torch.float32)
out = gat(x, adj)
print(f"  Input:  {x.shape}")
print(f"  Output: {out.shape} (expected [5, 32] with concat=True, 4 heads * 8)")
assert out.shape == (5, 32), f"Unexpected shape: {out.shape}"
print("  [OK]")

# --- Test 2: DAGEncoder ---
print("\n[2] DAGEncoder")
from onpolicy.algorithms.utils.dag_encoder import DAGEncoder
encoder = DAGEncoder(node_feat_dim=7, hidden_dim=32, output_dim=32, num_heads=4, num_layers=2)
node_feats = torch.randn(8, 7)
adj = torch.zeros(8, 8)
# Pipeline: 0->1->2->3->4->5->6->7
for i in range(7):
    adj[i, i + 1] = 1
node_emb, graph_emb = encoder(node_feats, adj)
print(f"  Node embeddings: {node_emb.shape} (expected [8, 32])")
print(f"  Graph embedding: {graph_emb.shape} (expected [32])")
assert node_emb.shape == (8, 32)
assert graph_emb.shape == (32,)
print("  [OK]")

# --- Test 3: build_node_features ---
print("\n[3] build_node_features")
from onpolicy.envs.my.dag_generator import DAGGenerator
gen = DAGGenerator(seed=42)
wf = gen.generate_workflow('fork_join', 6, workflow_id="feat-test")
topo_order = wf.get_topological_order()
subtask_list = [wf.tasks[tid] for tid in topo_order]
feats, adj, mask = DAGEncoder.build_node_features(subtask_list, max_nodes=10)
print(f"  Features: {feats.shape} (expected [10, 7])")
print(f"  Adj:      {adj.shape} (expected [10, 10])")
print(f"  Mask:     {mask.shape}, valid nodes: {int(mask.sum())}")
assert feats.shape == (10, 7)
assert adj.shape == (10, 10)
assert int(mask.sum()) == 6
print("  [OK]")

# --- Test 4: R_Actor with DAG ---
print("\n[4] R_Actor with use_dag=True")
import argparse
args = argparse.Namespace(
    hidden_size=64, gain=0.01, use_orthogonal=True,
    use_policy_active_masks=True, use_naive_recurrent_policy=False,
    use_recurrent_policy=False, recurrent_N=1, algorithm_name='mappo',
    use_feature_normalization=True, use_dag=True,
    gnn_hidden_dim=32, gnn_num_heads=4,
    stacked_frames=1, layer_N=1,
    use_ReLU=True,
)
from gym import spaces
obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(12,))
action_space = spaces.Discrete(6)  # local + 4 edge + 1 cloud
from onpolicy.algorithms.r_mappo.algorithm.r_actor_critic import R_Actor
actor = R_Actor(args, obs_space, action_space, device=torch.device('cpu'))
print(f"  Actor created with use_dag={actor._use_dag}")
print(f"  Has dag_encoder: {hasattr(actor, 'dag_encoder')}")
print(f"  Has dag_gate: {hasattr(actor, 'dag_gate')}")

# Test forward without DAG (backward compatible)
obs = torch.randn(4, 12)
rnn_states = torch.zeros(4, 1, 64)
masks = torch.ones(4, 1)
avail = torch.ones(4, 6)
actions, log_probs, _ = actor(obs, rnn_states, masks, avail)
print(f"  Forward (no DAG): actions={actions.shape}, log_probs={log_probs.shape}")

# Test forward with DAG
dag_feats = torch.randn(8, 7)
dag_adj = torch.zeros(8, 8)
for i in range(7):
    dag_adj[i, i + 1] = 1
actions2, log_probs2, _ = actor(obs, rnn_states, masks, avail,
                                 dag_features=dag_feats, dag_adj=dag_adj)
print(f"  Forward (with DAG): actions={actions2.shape}, log_probs={log_probs2.shape}")
print("  [OK]")

# --- Test 5: R_Actor without DAG (original behavior) ---
print("\n[5] R_Actor with use_dag=False (backward compatible)")
args.use_dag = False
actor_orig = R_Actor(args, obs_space, action_space, device=torch.device('cpu'))
actions3, log_probs3, _ = actor_orig(obs, rnn_states, masks, avail)
print(f"  Forward: actions={actions3.shape}, log_probs={log_probs3.shape}")
print(f"  Has dag_encoder: {hasattr(actor_orig, 'dag_encoder')}")
print("  [OK]")

print("\n" + "=" * 60)
print("ALL PART 2 TESTS PASSED!")
print("=" * 60)
