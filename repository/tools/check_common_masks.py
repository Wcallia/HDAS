"""Small deterministic checks of the shared physical mask and repair path."""
import json
import sys
import numpy as np
from check_critic_consistency import build

args, runner = build(['--episode_length', '20'])
runner.warmup()
w = runner.envs.envs[0].world
rows = []
for dag_mask in (False, True):
    w._use_dag_mask = dag_mask
    w.servers[0]._is_faulted = True
    w.update_conn_state()
    for agent in w.agents:
        assert agent.avail_action[1] == 0
        expected = w._least_violating_fallback_action(agent)
        w._set_agent_action_index(agent, 1)
        w.update_agent_action_state(agent)
        assert agent.last_fallback_action['to'] == expected
        assert w._is_action_available(agent, expected)
    rows.append({'dag_mask': dag_mask, 'faulted_target_repaired_agents': len(w.agents)})
for method in ('collect_heft', 'collect_greedy_cloud'):
    result = getattr(runner, method)(0)
    for i, action in enumerate(result[1][0, :, 0]):
        assert w._is_action_available(w.agents[i], int(action)), (method, i, action)
    rows.append({'method': method, 'valid_actions': len(w.agents)})
print(json.dumps(rows, indent=2))
runner.envs.close()
