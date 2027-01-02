"""Runtime execution for the four methods and real interaction screening."""

from dataclasses import dataclass, field, replace
from time import perf_counter

import numpy as np
import torch

from .environment import HardConstraintError, ServiceEnvironment
from .learning import Rollout, Sample, optimize
from .policy import EMBED_DIM, GraphInputs, evaluate, version_kl
from .scenario import make_trace, trace_seed
from .versions import Versions


METHODS = ("Fixed EFT", "Frozen H-DAS", "State Update", "Online H-DAS")


@dataclass
class Run:
    results: list
    seconds: float
    jobs: int
    busy_seconds: list
    decision_ms: list
    wait_events: int
    hard_violations: int
    budget_breaches: int
    versions: list
    rollout: Rollout | None
    kl_values: list
    total_reward: float


@dataclass
class GraphCache:
    policy: object
    inputs: GraphInputs
    present: set = field(default_factory=set)

    def __post_init__(self):
        self.nodes = self.inputs.nodes.new_zeros((*self.inputs.nodes.shape[:2], EMBED_DIM))
        self.graphs = self.inputs.nodes.new_zeros((self.inputs.nodes.shape[0], EMBED_DIM))

    @torch.no_grad()
    def for_snapshot(self, snapshot):
        missing = sorted({pair[0] for pair in snapshot.pairs} - self.present)
        if missing:
            index = torch.tensor(missing)
            data = GraphInputs(self.inputs.nodes[index], self.inputs.adjacency[index],
                               self.inputs.edges[index])
            self.nodes[index], self.graphs[index] = self.policy.graph_embeddings(data)
            self.present.update(missing)
        return self.nodes, self.graphs


def _probe(candidate, active, trace, objective, config, attempt, archive, estimator_alpha):
    differences, divergences, times = [], [], []
    violations = 0
    probe_counts = []
    for probe, regime in enumerate(("stable", "joint")):
        scenario = replace(trace.scenario, regime=regime, requests=config.screen_requests)
        seed = trace_seed(trace.seed[0], "screen", *trace.seed[1:], attempt, probe)
        test = make_trace(scenario, seed, "screen")
        counts = {}
        for label, policy in (("candidate", candidate), ("active", active)):
            target = archive.probe(attempt, probe, label, test) if archive else None
            try:
                run = run_trajectory(test, "State Update", policy, objective,
                                     archive=target, compare=(candidate, active), estimator_alpha=estimator_alpha)
                if target:
                    target.complete(run)
            finally:
                if target:
                    target.close()
            counts[label] = sum(result.status == "on_time" for result in run.results)
            divergences.extend(run.kl_values)
            violations += run.hard_violations
            if label == "candidate":
                times.extend(run.decision_ms)
        differences.append((counts["candidate"] - counts["active"]) / scenario.requests)
        probe_counts.append({"seed": list(seed), "regime": regime, "requests": scenario.requests, **counts})
    return {
        "version_kl": max(0.0, float(np.mean(divergences))) if divergences else 0.0,
        "version_kl_samples": len(divergences),
        "on_time_delta": float(np.mean(differences)),
        "decision_max_ms": max(times, default=0.0),
        "hard_violations": violations,
        "probes": probe_counts,
    }


def run_trajectory(trace, method, policy, objective, *, control=None, learning=None,
                   archive=None, collect=False, max_events=None, behavior_version=0,
                   compare=None, estimator_alpha=0.2):
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    fixed = method == "Fixed EFT"
    online = method == "Online H-DAS"
    if (not fixed and policy is None) or (online and (control is None or learning is None)):
        raise ValueError("Required policy or online configuration missing")
    state_updates = method in ("State Update", "Online H-DAS")
    env = ServiceEnvironment(trace, update_estimates=state_updates, estimate_alpha=estimator_alpha)
    rng = np.random.default_rng(np.random.SeedSequence((*trace.seed, 91)))
    graphs = GraphInputs.from_trace(trace) if not fixed else None
    cache = GraphCache(policy, graphs) if not fixed else None
    hidden = policy.initial_hidden() if not fixed else None
    versions = Versions(policy, control, archive.checkpoint if archive else lambda *_: None) if online else None
    history = []
    buffer = []
    costs, divergences = [], []
    violations, breaches, jobs, total_reward, last_finish = 0, 0, 0, 0.0, 0.0
    snapshot, feedback = env.seek_decision()
    total_reward += feedback.reward(objective)
    if archive and (feedback.execution or feedback.results):
        archive.initial(feedback)

    def evaluate_at(model, observation, last_hidden):
        embedding = cache.for_snapshot(observation)
        return evaluate(model, observation, last_hidden, embedding)

    try:
        while snapshot is not None and (max_events is None or len(costs) < max_events):
            event = len(costs)
            if online and versions.boundary(event, snapshot.time):
                buffer.clear()
            current = versions.active.policy if online else policy
            version = versions.behavior if online else behavior_version
            begin = perf_counter()
            decision = None
            kind = "fixed_eft" if fixed else "learned"
            if online and versions.safe_only:
                kind = "fixed_eft_safety"
            elif not fixed:
                try:
                    decision = evaluate_at(current, snapshot, hidden)
                    action, log_probability = decision.sample(rng)
                    if not 0 <= action < len(snapshot.pairs):
                        raise HardConstraintError("Policy selected an unavailable pair")
                except (HardConstraintError, FloatingPointError) as error:
                    violations += 1
                    if online:
                        versions.rollback(event, snapshot.time, str(error))
                        buffer.clear()
                    decision = None
                    kind = "fixed_eft_safety"
            if decision is None:
                action = int(snapshot.eft_seconds.argmin())
                log_probability = 0.0
            decision_ms = (perf_counter() - begin) * 1000 + snapshot.build_ms
            if online and decision is not None and decision_ms > control.decision_ms:
                breaches += 1
                versions.rollback(event, snapshot.time, "decision_budget")
                buffer.clear()
                decision = None
                kind = "fixed_eft_safety"
                action = int(snapshot.eft_seconds.argmin())
                log_probability = 0.0
                decision_ms = (perf_counter() - begin) * 1000 + snapshot.build_ms
            pair = snapshot.pairs[action]
            prior = -current.eft_scale * snapshot.eft_seconds if current is not None else -snapshot.eft_seconds
            if compare is not None and decision is not None:
                # The candidate and active policy share the frozen encoders.
                # Score both on the same already encoded state without a
                # second feature pass. The probe still executes its own action.
                candidate, active = compare
                other = active if current is candidate else candidate
                eft = torch.from_numpy(snapshot.eft_seconds)
                with torch.no_grad():
                    logits, _ = other.score(decision.encoded, eft, torch.ones_like(eft, dtype=torch.bool))
                    if current is candidate:
                        divergences.append(float(version_kl(decision.logits, logits)))
                    else:
                        divergences.append(float(version_kl(logits, decision.logits)))
            try:
                env.dispatch(pair, version if kind == "learned" else -1)
            except HardConstraintError:
                # A disagreement between candidate enumeration and the final
                # guard indicates an implementation error worth preserving.
                violations += 1
                if online:
                    versions.rollback(event, snapshot.time, "dispatch_guard")
                raise
            costs.append(decision_ms)
            after, feedback = env.seek_decision()
            reward = feedback.reward(objective)
            total_reward += reward
            jobs += len(feedback.execution)
            last_finish = max(last_finish, max((job.end for job in feedback.execution), default=0.0))
            if archive:
                archive.decision(event, snapshot, hidden, version if kind == "learned" else -1,
                                 kind, prior, action, log_probability, reward, feedback, decision_ms,
                                 decision.value if decision is not None else None)
            if decision is not None:
                sample = Sample(snapshot, hidden, decision.encoded, action, log_probability,
                                decision.value, version, feedback, reward)
                hidden = decision.hidden_after
                if collect:
                    history.append(sample)
                if online and versions.pending is None:
                    buffer.append(sample)
            if online and not versions.safe_only and versions.observe(feedback.results, event + 1, env.now):
                buffer.clear()
            if online and after is not None and len(buffer) == control.update_events and versions.pending is None:
                bootstrap = evaluate_at(versions.active.policy, after, hidden).value
                training = Rollout(buffer, graphs, bootstrap)
                training_event = event + 1

                def worker(candidate, active, attempt, training=training, training_event=training_event):
                    update_rng = np.random.default_rng(np.random.SeedSequence(
                        (*trace.seed, 93, training_event, attempt)
                    ))
                    started = perf_counter()
                    details = optimize(candidate, [training], learning, update_rng, online=True)
                    details["ppo_ms"] = (perf_counter() - started) * 1000
                    details["batch_behavior_version"] = training.samples[0].behavior_version
                    if control.screen:
                        started = perf_counter()
                        details.update(_probe(candidate, active, trace, objective, control, attempt, archive,
                                              estimator_alpha))
                        details["screen_ms"] = (perf_counter() - started) * 1000
                    return details

                versions.submit(training_event, after.time, worker)
                buffer = []
            snapshot = after
        bootstrap = evaluate_at(policy, snapshot, hidden).value if collect and snapshot is not None else 0.0
    finally:
        if online:
            versions.close(len(costs), env.now)
    results = sorted(env.results.values(), key=lambda result: result.request)
    finished = max((result.terminal for result in results), default=0.0)
    return Run(results, max(finished, last_finish), jobs, env.busy_seconds.tolist(), costs, env.wait_events,
               violations, breaches, versions.log if online else [],
               Rollout(history, graphs, bootstrap) if collect else None, divergences, total_reward)
