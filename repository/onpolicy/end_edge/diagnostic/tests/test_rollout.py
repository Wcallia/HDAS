import io
import json

import numpy as np
import torch

from onpolicy.end_edge.diagnostic.rollout import parity, run_group, sample_index, zero_residual_copy
from onpolicy.end_edge.environment import Objective
from onpolicy.end_edge.policy import Decision, Policy, parameter_hash
from onpolicy.end_edge.runner import run_trajectory
from onpolicy.end_edge.scenario import Scenario, make_trace, trace_seed


def _trace():
    config = Scenario(8, 4, "general", 0.9, "joint", 12, 2.0)
    return make_trace(config, trace_seed(7010202, "development", 20, 0), "development")


def test_diagnostic_sampling_matches_original_action_selection():
    rng = np.random.default_rng(170)
    original = np.random.default_rng(170)
    logits = torch.tensor([-0.2, -2.0, 0.4, 0.4], dtype=torch.float64)
    decision = Decision(torch.zeros(1), logits, 0.0, torch.zeros(1))
    probabilities = logits.softmax(0).numpy()
    assert [sample_index(probabilities, rng) for _ in range(80)] == [decision.sample(original)[0] for _ in range(80)]


def test_zero_residual_actor_matches_eft_and_preserves_the_trained_weights():
    torch.set_num_threads(1)
    torch.manual_seed(9)
    model = Policy()
    model.eval()
    with torch.no_grad():
        model.residual_head[-1].weight.fill_(0.1)
    original_hash = parameter_hash(model)
    zero = zero_residual_copy(model)
    trace = _trace()
    a1 = run_group(trace, "A1", None, eft_scale=model.eft_scale, archive=io.StringIO())
    a3 = run_group(trace, "A3", zero, eft_scale=model.eft_scale, archive=io.StringIO())
    assert parity(a1, a3)["identical"]
    assert parameter_hash(model) == original_hash
    assert parameter_hash(zero, trunk_only=True) == parameter_hash(model, trunk_only=True)


def test_archived_probability_is_normalized_and_uses_only_legal_pairs():
    stream = io.StringIO()
    trace = _trace()
    result = run_group(trace, "A2", None, eft_scale=1.0, archive=stream)
    rows = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert len(rows) == result.metrics["decision"]["dispatches"]
    for row in rows:
        legal = [[*task, node] for task, mask in zip(row["ready"], row["mask"])
                 for node, allowed in enumerate(mask) if allowed]
        np.testing.assert_allclose(np.sum(row["behavior_probability"]), 1.0)
        assert legal == row["legal_pairs"]
        assert row["action"] == legal[row["action_index"]]
        assert all(score[2] == 0.0 for score in row["scores"])



def test_a4_matches_frozen_hdas_entry_point():
    torch.set_num_threads(1)
    torch.manual_seed(18)
    model = Policy()
    model.eval()
    with torch.no_grad():
        model.residual_head[-1].weight.fill_(0.07)
    trace = _trace()
    a4 = run_group(trace, "A4", model, eft_scale=model.eft_scale, archive=io.StringIO())
    frozen = run_trajectory(trace, "Frozen H-DAS", model, Objective(0.025, 0.200699, 0.05))
    assert a4.results == frozen.results
    assert len(a4.decisions) == len(frozen.decision_ms)
