"""Run artifacts. Trace, event and checkpoint files stay in the run directory."""

from dataclasses import asdict
import gzip
import json
from pathlib import Path

import torch


def write_json(path, value):
    path = Path(path)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                       encoding="utf-8")
    pending.replace(path)


def _append(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def write_trace(path, trace):
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=1) as stream:
        _append(stream, {
            "seed": trace.seed, "role": trace.role, "scenario": asdict(trace.scenario),
            "nodes": list(map(asdict, trace.nodes)), "links_kb_per_s": trace.links_kb_per_s,
            "change_time_s": trace.change_time, "early_end_s": trace.early_end,
            "requests": [
                {"id": req.index, "arrive_s": req.arrival, "deadline_s": req.deadline,
                 "origin": req.origin, "reference_s": req.reference_seconds,
                 "tasks": {key: dict(req.graph.nodes[key]) for key in req.order},
                 "task_order": req.order, "dependencies": list(req.graph.edges())}
                for req in trace.requests
            ],
            "rate_noise": trace.rate_noise.tolist(), "faults": sorted(trace.faults),
        })


def write_checkpoint(path, policy, digest):
    torch.save({"parameters": policy.state_dict(), "parameter_sha256": digest,
                "policy": {"use_prior": policy.use_prior, "use_dag": policy.use_dag,
                           "eft_scale": policy.eft_scale}}, path)


class Archive:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.events = gzip.open(self.directory / "decisions.jsonl.gz", "wt",
                                encoding="utf-8", compresslevel=1)

    def initial(self, feedback):
        _append(self.events, {"type": "before_first_decision", "feedback": asdict(feedback)})

    def decision(self, event, snapshot, hidden, version, kind, prior, action,
                 log_probability, reward, feedback, decision_ms, value):
        _append(self.events, {
            "type": "dispatch", "event": event, "decision_time_s": snapshot.time,
            "behavior_version": version, "policy_kind": kind,
            "state": snapshot.state.tolist(), "hidden_before": hidden.tolist() if hidden is not None else None,
            "ready": snapshot.ready, "candidate_mask": snapshot.mask.tolist(),
            "nodes": [dict(zip(("kind", "nominal_cycles_per_s", "slots", "occupied",
                                "estimated_capacity_ratio"), resource)) for resource in snapshot.resources],
            "legal_pairs": snapshot.pairs, "dag_task_indices": snapshot.task_indices.tolist(),
            "pair_features": snapshot.features.tolist(), "eft_seconds": snapshot.eft_seconds.tolist(),
            "eft_prior_logits": prior.tolist(), "action_index": action, "action": snapshot.pairs[action],
            "behavior_log_probability": log_probability, "decision_ms": decision_ms, "value": value,
            "reward": reward, "reward_version": 1, "feedback": asdict(feedback),
        })

    def checkpoint(self, model_id, policy, digest):
        path = self.directory / "checkpoints"
        path.mkdir(exist_ok=True)
        write_checkpoint(path / f"model_{model_id:04d}.pt", policy, digest)

    def probe(self, attempt, probe, label, trace):
        path = self.directory / "screen" / f"{attempt:04d}" / f"probe_{probe}"
        path.mkdir(parents=True, exist_ok=True)
        if label == "candidate":
            write_trace(path / "trace.jsonl.gz", trace)
        return Archive(path / label)

    def complete(self, run):
        write_json(self.directory / "requests.json", list(map(asdict, run.results)))
        write_json(self.directory / "versions.json", run.versions)
        write_json(self.directory / "execution.json", {
            "trajectory_seconds": run.seconds, "jobs": run.jobs, "busy_seconds": run.busy_seconds,
            "decision_ms": run.decision_ms, "wait_events": run.wait_events,
            "hard_constraint_violations": run.hard_violations, "budget_breaches": run.budget_breaches,
            "total_reward": run.total_reward,
        })

    def close(self):
        self.events.close()
