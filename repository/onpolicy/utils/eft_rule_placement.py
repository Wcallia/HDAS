# -*- coding: utf-8 -*-
"""Current rule-baseline placement: env-fixed task order + min-EFT.

This is the placement rule used by tools/revision_experiment.py:_heft_action.
upward_rank is not used to choose the action. Tie-break is lowest action index
(candidates are scanned in index order; min() keeps the first minimum).
"""
from __future__ import annotations

import numpy as np


def min_eft_placement_action(world, agent, avail, n):
    """Place the agent's currently assigned (or bound background) task by min EFT.

    Matches the historical _heft_action branches:
    - only avail[a] == 1 and finite _projected_completion_time are candidates;
    - tie: lowest action index;
    - no finite candidate, idle/background: 0 if avail[0] == 1 else
      world._least_violating_fallback_action(agent);
    - no finite candidate, assigned DAG subtask:
      world._least_violating_fallback_action(agent)
      (which itself returns 0 if it also finds no finite available EFT).
    """
    st, _wf = world._current_agent_subtasks.get(agent.id, (None, None))
    cands = []
    for a in range(n):
        if avail[a] != 1:
            continue
        eft = world._projected_completion_time(agent, a)
        if np.isfinite(eft):
            cands.append((eft, a))
    if cands:
        return int(min(cands, key=lambda x: x[0])[1])
    if st is None:
        return 0 if avail[0] == 1 else int(world._least_violating_fallback_action(agent))
    return int(world._least_violating_fallback_action(agent))
