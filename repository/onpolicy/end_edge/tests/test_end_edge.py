from copy import deepcopy
from pathlib import Path
from dataclasses import replace
import gzip
import json

import numpy as np
import pytest
import torch

from onpolicy.end_edge.archive import Archive, write_trace
from onpolicy.end_edge.audit_actor import inventory
from onpolicy.end_edge.calibrate import _quality, _reward
from onpolicy.end_edge.environment import HardConstraintError, Objective, ServiceEnvironment
from onpolicy.end_edge.experiment import _case_design, _validate_config
from onpolicy.end_edge.learning import Learning, Rollout, optimize
from onpolicy.end_edge.policy import ONLINE_PREFIXES, Policy, knowledge_kl, parameter_hash, version_kl
from onpolicy.end_edge.runner import run_trajectory
from onpolicy.end_edge.scenario import Scenario, make_trace, trace_seed
from onpolicy.end_edge.statistics import pair_interval
from onpolicy.end_edge.versions import Control, Versions


OBJECTIVE = Objective(0.05, 0.02, 0.1)
LEARNING = Learning(1e-4, 1, 8, 0.02)
CONTROL = Control(5000, 30000, 0.05, 8, 2, 4, 2, update_events=8)


@pytest.fixture(autouse=True)
def single_thread():
    torch.set_num_threads(1)
    torch.manual_seed(9)


def world(*, tasks=8, regime="joint", requests=16, load=0.6):
    config = Scenario(tasks, 4, "general", load, regime, requests, 2.5)
    return make_trace(config, trace_seed(21, "smoke", 0), "smoke")


def test_legacy_inventory_distinguishes_p12_residual_groups():
    data = inventory()
    assert len(data["p12_residual_parameter_names"]) == 10
    assert "p12_meta_head.0.weight" in data["p12_residual_parameter_names"]
    assert "p12_meta_head.0.weight" not in data["profiles"]["legacy"]["parameters"]
    assert "dag_encoder.gat_layers.0.W.weight" in data["profiles"]["p12"]["parameters"]


def test_candidates_support_only_ready_reachable_and_free():
    trace = world()
    env = ServiceEnvironment(trace, update_estimates=False)
    state, _ = env.seek_decision()
    assert state.pairs == tuple((*state.ready[row], col) for row, col in np.argwhere(state.mask))
    assert len(state.pairs) and np.isfinite(state.eft_seconds).all()
    request, task, node = state.pairs[0]
    with pytest.raises(HardConstraintError):
        env.dispatch((request, task, len(trace.nodes)), 0)
    assert not any(env.occupied)
    env.dispatch(state.pairs[0], 0)
    with pytest.raises(HardConstraintError):
        env.dispatch((request, task, node), 0)
    assert env.occupied[node] == 1


def test_piecewise_service_accounts_for_in_flight_capacity_drop():
    env = ServiceEnvironment(world(), update_estimates=False)
    mid = env.trace.change_time
    assert env._service_end(mid - 0.25, 0.95, 0.7) == pytest.approx(mid + 1.0)
    assert env._service_end(mid + 1.0, 0.7, 0.7) == pytest.approx(mid + 2.0)


def test_retry_and_timeout_settle_each_original_request_once():
    trace = world(regime="stable")
    initial = ServiceEnvironment(trace, update_estimates=False).seek_decision()[0]
    index, task, node = initial.pairs[int(initial.eft_seconds.argmin())]
    trace = replace(trace, faults=frozenset({(index, task, node, 1)}))
    env = ServiceEnvironment(trace, update_estimates=True)
    snapshot, _ = env.seek_decision()
    outcomes, jobs = [], []
    while snapshot is not None:
        env.dispatch(snapshot.pairs[int(snapshot.eft_seconds.argmin())], 0)
        snapshot, feedback = env.seek_decision()
        outcomes.extend(feedback.results)
        jobs.extend(feedback.execution)
    attempts = [job for job in jobs if (job.request, job.task) == (index, task)]
    assert [job.attempt for job in attempts] == [1, 2]
    assert [job.valid for job in attempts] == [False, True]
    assert len(outcomes) == len({result.request for result in outcomes}) == len(trace.requests)
    assert all(result.terminal <= result.deadline for result in outcomes)
    assert not np.allclose(env.capacity_ratios, 1.0)
    assert env.wait_events > 0


def test_role_seed_and_paired_eft_are_reproducible():
    trace = world()
    trace2 = world()
    np.testing.assert_array_equal(trace.rate_noise, trace2.rate_noise)
    assert [req.deadline for req in trace.requests] == [req.deadline for req in trace2.requests]
    with pytest.raises(ValueError):
        make_trace(trace.scenario, trace.seed, "test")
    outputs = [run_trajectory(test, "Fixed EFT", None, OBJECTIVE) for test in (trace, trace2)]
    assert outputs[0].results == outputs[1].results
    assert outputs[0].busy_seconds == outputs[1].busy_seconds


def test_behavior_probability_matches_ppo_and_frozen_parameters_are_not_updated():
    trace = world()
    policy = Policy()
    trial = run_trajectory(trace, "Frozen H-DAS", policy, OBJECTIVE, collect=True, max_events=16)
    rollout = trial.rollout
    candidate = deepcopy(policy)
    candidate.freeze_for_online()
    trainable = {name for name, parameter in candidate.named_parameters() if parameter.requires_grad}
    assert trainable
    assert all(name.startswith(ONLINE_PREFIXES) for name in trainable)
    before = parameter_hash(candidate)
    frozen = parameter_hash(candidate, trunk_only=True)
    for sample in rollout.samples:
        eft = torch.from_numpy(sample.snapshot.eft_seconds)
        logits, _ = candidate.score(sample.encoded, eft, torch.ones_like(eft, dtype=torch.bool))
        assert float(logits.detach().log_softmax(-1)[sample.action]) == pytest.approx(sample.log_probability)
    log = optimize(candidate, [rollout], LEARNING, np.random.default_rng(1), online=True)
    assert log["samples"] == len(rollout.samples) == 16
    assert parameter_hash(candidate) != before
    assert parameter_hash(candidate, trunk_only=True) == frozen
    assert parameter_hash(policy) == before
    mixed = Rollout([rollout.samples[0], replace(rollout.samples[1], behavior_version=1)],
                    rollout.graphs, 0.0)
    with pytest.raises(ValueError, match="one behavior version"):
        optimize(candidate, [mixed], LEARNING, np.random.default_rng(1), online=True)


def test_kl_directions_use_separate_reference_distributions():
    eft = torch.tensor([[0.0, 3.0, 1.0]], dtype=torch.float64)
    mask = torch.tensor([[True, True, False]])
    p = torch.tensor([[-1.1, 0.5, -1e10]], dtype=torch.float64)
    a = torch.tensor([[0.0, 0.0, -1e10]], dtype=torch.float64)
    ref = torch.log_softmax(torch.tensor([0.0, -3.0]), dim=0)
    log_p = torch.log_softmax(p[0, :2], dim=0)
    assert float(knowledge_kl(Policy(), p, eft, mask)) == pytest.approx(float((log_p.exp() * (log_p - ref)).sum()))
    assert float(version_kl(p[0], a[0])) != pytest.approx(float(version_kl(a[0], p[0])))
    assert float(version_kl(p[0], a[0])) != pytest.approx(float(knowledge_kl(Policy(), p, eft, mask)))


def test_dual_versions_activate_rollback_and_reject_on_boundary():
    model = Policy()
    original = parameter_hash(model)
    manager = Versions(model, CONTROL, lambda *args: None)

    def valid(candidate, active, attempt):
        assert parameter_hash(active) == original
        with torch.no_grad():
            candidate.residual_head[-1].bias.add_(0.1)
        return {"hard_violations": 0, "version_kl": 0.008,
                "on_time_delta": 0.0, "decision_max_ms": 1.0}

    try:
        manager.submit(8, 3.0, valid)
        assert not manager.boundary(9, 4.0)
        assert parameter_hash(manager.active.policy) == original
        assert manager.boundary(10, 4.0)
        assert manager.behavior == 1
        assert parameter_hash(manager.active.policy) != original
        misses = [type("Result", (), {"status": "timeout"})() for _ in range(16)]
        assert manager.observe(misses, 11, 4.5)
        assert manager.behavior == 2
        assert parameter_hash(manager.active.policy) == original

        def failing(candidate, active, attempt):
            return {**valid(candidate, active, attempt), "version_kl": 0.04}

        manager.submit(20, 8.0, failing)
        assert not manager.boundary(22, 9.0)
        assert manager.log[-1]["reasons"] == ["version_kl"]
        assert parameter_hash(manager.active.policy) == original
    finally:
        manager.close(26, 9.0)


def test_runtime_updates_log_independent_interactions(tmp_path):
    trace = world(requests=8)
    policy = Policy()
    original = parameter_hash(policy)
    archive = Archive(tmp_path / "trajectory")
    write_trace(archive.directory / "trace.jsonl.gz", trace)
    try:
        control = replace(CONTROL, max_kl=2.0, max_drop=0.99)
        run = run_trajectory(trace, "Online H-DAS", policy, OBJECTIVE,
                             control=control, learning=LEARNING, archive=archive)
        archive.complete(run)
    finally:
        archive.close()
    active = [event for event in run.versions if event["action"] == "activated"]
    assert active and run.hard_violations == 0
    assert active[0]["candidate_sha256"] != original
    assert parameter_hash(policy) == original
    assert all(count["seed"][1] != trace.seed[1] for count in active[0]["probes"])
    assert all(count["requests"] == control.screen_requests for count in active[0]["probes"])
    with gzip.open(archive.directory / "decisions.jsonl.gz", "rt", encoding="utf-8") as stream:
        events = [json.loads(line) for line in stream]
    assert all(event["action"] == event["legal_pairs"][event["action_index"]] for event in events)
    assert len(set(event["behavior_version"] for event in events)) > 1
    assert len({result.request for result in run.results}) == len(trace.requests)


def test_service_quality_alert_without_previous_version_preserves_ablation():
    model = Policy(use_prior=False)
    manager = Versions(model, CONTROL, lambda *args: None)
    try:
        assert not manager.rollback(10, 1.0, "service_quality")
        assert not manager.safe_only
        assert manager.log[-1]["action"] == "rollback_unavailable"
        assert manager.rollback(11, 1.1, "decision_budget")
        assert manager.safe_only
    finally:
        manager.close(11, 1.1)


def test_formal_design_covers_required_axes_and_explicit_parameter_values():
    directory = Path(__file__).resolve().parents[1]
    template = json.loads((directory / "formal_template.json").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="scenario.deadline_multiple"):
        _validate_config(template)
    smoke = json.loads((directory / "smoke.json").read_text(encoding="utf-8"))
    template["scenario"] = smoke["scenario"]
    cases = _case_design(template)
    assert len(cases) == 100
    assert {scenario.nodes for _, scenario in cases} == {4, 8}
    assert {scenario.tasks for _, scenario in cases} == {8, 14, 20}
    assert {scenario.load for _, scenario in cases} == {0.6, 0.9, 1.2}
    for regime in ("stable", "load_step", "capacity_drop", "link_shift", "joint"):
        regimes = [scenario for _, scenario in cases if scenario.regime == regime]
        assert len(regimes) == 20
        assert {scenario.structure for scenario in regimes} == {"pipeline", "fork_join", "general"}
    template["trajectories_per_regime"] = 19
    with pytest.raises(ValueError, match="20 independent trajectories"):
        _case_design(template)


def test_calibration_coefficients_are_positive_and_quality_is_persistent():
    rows = [
        {"residence": [1.0, 2.0], "transfer": [0.5, 1.0], "miss_residence": [2.0],
         "on_time_rate": 0.5, "outcomes": [True, False] * 72},
        {"residence": [1.0, 2.0], "transfer": [0.5, 1.0], "miss_residence": [2.0],
         "on_time_rate": 0.0, "outcomes": [False] * 144},
    ]
    objective, scale = _reward(rows)
    assert objective["residence"] == pytest.approx(0.05 / scale["median_normalized_residence"], abs=1e-6)
    assert objective["transfer"] == pytest.approx(0.02 / scale["median_normalized_transfer"], abs=1e-6)
    window, floor, strikes, diagnostic = _quality(rows)
    assert window == 24 and floor >= 1 / 24 and strikes == 4
    assert diagnostic["alert_fraction"][strikes] == 0.5


def test_bootstrap_resamples_paired_trajectory_differences():
    equal = [("stable", 0.8, 0.7), ("stable", 0.6, 0.5), ("joint", 0.9, 0.8), ("joint", None, 0.8)]
    paired = pair_interval(equal, seed=8, draws=100)
    assert paired["n_pairs"] == 3
    assert paired["delta"] == pytest.approx(0.10)
    assert paired["ci95"] == pytest.approx([0.10, 0.10])
    assert pair_interval(equal[:1], seed=8, draws=100)["ci95"] is None
