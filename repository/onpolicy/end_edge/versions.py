"""Candidate isolation, event-boundary publication, and rollback."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from time import perf_counter

import torch

from .policy import parameter_hash


@dataclass(frozen=True)
class Control:
    decision_ms: float
    update_ms: float
    quality_floor: float
    quality_window: int
    quality_strikes: int
    screen_requests: int
    publication_events: int
    update_events: int = 256
    max_kl: float = 0.02
    max_drop: float = 0.01
    screen: bool = True

    def __post_init__(self):
        if any(not isfinite(v) or v <= 0 for v in (self.decision_ms, self.update_ms)):
            raise ValueError("Decision and update budgets must be finite and positive")
        if not 0 <= self.quality_floor <= 1 or not 0 <= self.max_drop < 1:
            raise ValueError("Invalid completion-rate settings")
        if not isfinite(self.max_kl) or self.max_kl < 0:
            raise ValueError("Invalid policy-version KL threshold")
        if min(self.quality_window, self.quality_strikes, self.update_events, self.publication_events) < 1:
            raise ValueError("Event thresholds must be positive")
        if self.screen_requests < 4:
            raise ValueError("Interaction probes need at least four requests each")


@dataclass(frozen=True)
class Version:
    model_id: int
    policy: object
    digest: str


class Versions:
    def __init__(self, initial, control, save_checkpoint):
        initial.freeze_for_online()
        self.stack = [Version(0, initial, parameter_hash(initial))]
        self.control = control
        self.save_checkpoint = save_checkpoint
        self.behavior = 0
        self.attempt = 0
        self.safe_only = False
        self.pending = None
        self.log = []
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._quality = []
        self._bad_windows = 0

    @property
    def active(self):
        return self.stack[-1]

    def _record(self, event, time, action, **data):
        self.log.append({"event": event, "time_s": time, "action": action,
                         "behavior_version": self.behavior, "model_id": self.active.model_id, **data})

    def submit(self, event, time, worker):
        if self.pending is not None:
            raise RuntimeError("Only one candidate may be pending")
        self.attempt += 1
        model_id = self.attempt
        source = self.active
        behavior = self.behavior
        self._record(event, time, "submitted", candidate_id=model_id, source_sha256=source.digest)

        def build():
            started = perf_counter()
            candidate = deepcopy(source.policy)
            candidate.freeze_for_online()
            details = {}
            error = None
            try:
                details = worker(candidate, source.policy, model_id)
                if not all(torch.isfinite(p).all() for p in candidate.parameters()):
                    raise FloatingPointError("Candidate has nonfinite parameters")
            except FloatingPointError as exc:
                error = str(exc)
            if parameter_hash(source.policy) != source.digest:
                raise AssertionError("Candidate modified the active model")
            if parameter_hash(candidate, trunk_only=True) != parameter_hash(source.policy, trunk_only=True):
                raise AssertionError("Online update modified a frozen parameter or setting")
            return candidate, details, (perf_counter() - started) * 1000, error

        ready_at = event + self.control.publication_events
        self.pending = (model_id, behavior, ready_at, self._executor.submit(build))

    def boundary(self, event, time, *, closing=False):
        if self.pending is None:
            return False
        model_id, behavior, ready_at, future = self.pending
        if event < ready_at and not closing:
            return False
        # The host may wait at this deterministic logical boundary. Earlier
        # dispatches continue under Active while the worker trains and probes.
        waited = perf_counter()
        candidate, details, update_ms, error = future.result()
        barrier_ms = (perf_counter() - waited) * 1000
        self.pending = None
        reasons = []
        if closing:
            reasons.append("trajectory_ended")
        if behavior != self.behavior:
            reasons.append("stale_active_version")
        if error:
            reasons.append("nonfinite_candidate")
        if update_ms > self.control.update_ms:
            reasons.append("update_budget")
        if self.control.screen and not error:
            if details["hard_violations"]:
                reasons.append("hard_constraint")
            if details["version_kl"] > self.control.max_kl:
                reasons.append("version_kl")
            if details["on_time_delta"] < -self.control.max_drop - 1e-12:
                reasons.append("completion_rate")
            if details["decision_max_ms"] > self.control.decision_ms:
                reasons.append("decision_budget")
        digest = None if error else parameter_hash(candidate)
        if digest is not None:
            self.save_checkpoint(model_id, candidate, digest)
        if not reasons:
            self.stack.append(Version(model_id, candidate, digest))
            self._new_behavior()
        self._record(event, time, "rejected" if reasons else "activated",
                     source_behavior_version=behavior, candidate_id=model_id, candidate_sha256=digest,
                     reasons=reasons, update_ms=update_ms, publication_barrier_ms=barrier_ms,
                     error=error, **details)
        return not reasons

    def _new_behavior(self):
        self.behavior += 1
        self._quality.clear()
        self._bad_windows = 0

    def rollback(self, event, time, reason):
        if len(self.stack) <= 1:
            if reason == "service_quality":
                self._record(event, time, "rollback_unavailable", reason=reason)
                return False
            if not self.safe_only:
                self.safe_only = True
                self._new_behavior()
                self._record(event, time, "fallback_to_eft", reason=reason)
                return True
            return False
        previous = self.stack.pop()
        self._new_behavior()
        self._record(event, time, "rollback", reason=reason, previous_model_id=previous.model_id,
                     active_sha256=self.active.digest)
        return True

    def observe(self, results, event, time):
        for result in results:
            self._quality.append(result.status == "on_time")
            if len(self._quality) == self.control.quality_window:
                rate = sum(self._quality) / len(self._quality)
                self._bad_windows = self._bad_windows + 1 if rate < self.control.quality_floor else 0
                self._quality.clear()
                if self._bad_windows >= self.control.quality_strikes:
                    self._bad_windows = 0
                    if self.rollback(event, time, "service_quality"):
                        return True
        return False

    def close(self, event, time):
        try:
            self.boundary(event, time, closing=True)
        finally:
            self._executor.shutdown(wait=True)
