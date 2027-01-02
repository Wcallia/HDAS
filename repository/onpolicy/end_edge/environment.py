"""Three-plane, discrete-event simulation with legal joint actions."""

from dataclasses import dataclass, field
import heapq
from itertools import count
from math import isfinite
from time import perf_counter

import numpy as np

from onpolicy.envs.my.dag_workflow import DAGWorkflow

from .scenario import Request, Trace


PAIR_DIM = 10
STATE_DIM = 10


@dataclass(frozen=True)
class Objective:
    residence: float
    transfer: float
    failure: float

    def __post_init__(self):
        if any(not isfinite(x) or x < 0 for x in (self.residence, self.transfer, self.failure)):
            raise ValueError("Reward coefficients must be finite and nonnegative")


@dataclass(frozen=True)
class Snapshot:
    time: float
    state: np.ndarray
    ready: tuple[tuple[int, str], ...]
    mask: np.ndarray
    pairs: tuple[tuple[int, str, int], ...]
    task_indices: np.ndarray
    features: np.ndarray
    eft_seconds: np.ndarray
    build_ms: float
    resources: tuple[tuple[str, float, int, int, float], ...]


@dataclass(frozen=True)
class Job:
    request: int
    task: str
    node: int
    behavior_version: int
    attempt: int
    start: float
    compute_start: float
    compute_end: float
    end: float
    wire_seconds: float
    wire_kb: float
    links: tuple[tuple[int, int, float, float], ...]
    valid: bool


@dataclass(frozen=True)
class Result:
    request: int
    arrival: float
    deadline: float
    terminal: float
    status: str
    result_version: int = 1

    @property
    def residence(self):
        return self.terminal - self.arrival


@dataclass
class Feedback:
    execution: list[Job] = field(default_factory=list)
    results: list[Result] = field(default_factory=list)
    residence_integral: float = 0.0
    transfer_normalized: float = 0.0

    def reward(self, objective):
        delivered = sum(result.status == "on_time" for result in self.results)
        failed = len(self.results) - delivered
        return (delivered - objective.failure * failed
                - objective.residence * self.residence_integral
                - objective.transfer * self.transfer_normalized)


class HardConstraintError(RuntimeError):
    """The requested dispatch was illegal. No execution state has changed."""


class ServiceEnvironment:
    def __init__(self, trace: Trace, *, update_estimates: bool, estimate_alpha=0.2, max_retries=1):
        if not 0 < estimate_alpha <= 1 or max_retries < 0:
            raise ValueError("Invalid estimator gain or retry limit")
        self.trace = trace
        self.update_estimates = update_estimates
        self.estimate_alpha = estimate_alpha
        self.max_retries = max_retries
        self.now = 0.0
        self.active: dict[int, DAGWorkflow] = {}
        self.results: dict[int, Result] = {}
        self._on_time = 0
        self.attempts: dict[tuple[int, str], int] = {}
        self.occupied = [0] * len(trace.nodes)
        self.busy_seconds = np.zeros(len(trace.nodes))
        self.capacity_ratios = np.ones(len(trace.nodes))
        self.task_indices = [{task: index for index, task in enumerate(req.order)}
                             for req in trace.requests]
        self.wait_events = 0
        self.last_decision = 0.0
        self._resident_weight = 0.0
        self._resident_integral = 0.0
        self._events = []
        self._sequence = count()
        for request in trace.requests:
            self._push(request.arrival, 2, "arrival", request.index)
            self._push(request.deadline, 1, "deadline", request.index)

    def _push(self, time, priority, event, payload):
        heapq.heappush(self._events, (time, priority, next(self._sequence), event, payload))

    def _settle(self, request, status, feedback):
        # All retries share the same original request. Only its terminal
        # settlement generates a completion or failure reward.
        if request.index in self.results:
            raise AssertionError("Duplicate terminal settlement")
        result = Result(request.index, request.arrival, request.deadline, self.now, status)
        self.results[request.index] = result
        self._on_time += status == "on_time"
        del self.active[request.index]
        self._resident_weight -= 1.0 / request.reference_seconds
        feedback.results.append(result)

    def _finish(self, job, feedback):
        self.occupied[job.node] -= 1
        self.busy_seconds[job.node] += job.compute_end - job.compute_start
        request = self.trace.requests[job.request]
        feedback.execution.append(job)
        feedback.transfer_normalized += job.wire_kb / request.payload_kb
        if self.update_estimates:
            base = self._lane_rate(job.node)
            workload = request.graph.nodes[job.task]["compute_workload"]
            sample = workload / ((job.compute_end - job.compute_start) * base)
            self.capacity_ratios[job.node] += self.estimate_alpha * (sample - self.capacity_ratios[job.node])

        workflow = self.active.get(job.request)
        if workflow is None:
            # Jobs may drain after the original request timed out.
            return
        if job.valid:
            workflow.mark_task_finished(job.task, self.now)
            if workflow.is_complete():
                self._settle(request, "on_time", feedback)
        elif job.attempt <= self.max_retries and self.now < request.deadline:
            task = workflow.tasks[job.task]
            task.status = "ready"
            task.placement = -1
        else:
            workflow.mark_task_failed(job.task)
            self._settle(request, "failed", feedback)

    def _advance(self, feedback):
        time = self._events[0][0]
        self._resident_integral += max(0.0, self._resident_weight) * (time - self.now)
        self.now = time
        while self._events and self._events[0][0] == time:
            _, _, _, event, payload = heapq.heappop(self._events)
            if event == "finish":
                self._finish(payload, feedback)
            elif event == "arrival":
                request = self.trace.requests[payload]
                workflow = DAGWorkflow(str(request.index), request.graph, request.deadline - request.arrival)
                workflow.create_time = self.now
                self.active[payload] = workflow
                self._resident_weight += 1.0 / request.reference_seconds
            elif payload in self.active:
                self._settle(self.trace.requests[payload], "timeout", feedback)

    def _lane_rate(self, node):
        resource = self.trace.nodes[node]
        return resource.cycles_per_second / resource.slots

    def _route(self, request: Request, workflow: DAGWorkflow, task_id, node):
        """Return reachable input routes and the optional result return route."""
        if self.occupied[node] >= self.trace.nodes[node].slots:
            return None
        if request.graph.nodes[task_id]["edge_only"] and self.trace.nodes[node].kind != "edge":
            return None
        task = workflow.tasks[task_id]
        if not task.is_ready:
            return None
        if task.predecessors:
            inputs = []
            for parent_id in task.predecessors:
                parent = workflow.tasks[parent_id]
                if parent.status != "finished" or parent.placement < 0:
                    return None
                inputs.append((parent.placement, node, parent.output_size))
        else:
            inputs = [(request.origin, node, task.input_size)]
        output = [] if task.successors else [(node, request.origin, task.output_size)]
        inputs = [(source, dest, kb) for source, dest, kb in inputs if source != dest]
        output = [(source, dest, kb) for source, dest, kb in output if source != dest]
        if any(self.trace.links_kb_per_s[source][dest] <= 0 for source, dest, _ in inputs + output):
            return None
        return inputs, output

    def _snapshot(self):
        start = perf_counter()
        ready = tuple((request, task.task_id) for request, workflow in self.active.items()
                      for task in workflow.get_ready_tasks())
        if not ready:
            return None
        nodes = self.trace.nodes
        if all(occupied == node.slots for occupied, node in zip(self.occupied, nodes)):
            return None
        mask = np.zeros((len(ready), len(nodes)), dtype=np.bool_)
        link_factor = self._link_factor()
        observed_links = link_factor if self.now >= self.trace.change_time else 1.0
        pairs, indices, features, eft = [], [], [], []
        for row, (index, task_id) in enumerate(ready):
            workflow = self.active[index]
            request = self.trace.requests[index]
            task = workflow.tasks[task_id]
            ref = request.reference_seconds
            remaining = request.deadline - self.now
            for node, resource in enumerate(nodes):
                route = self._route(request, workflow, task_id, node)
                if route is None:
                    continue
                incoming, outgoing = route
                transfer = sum(size / (self.trace.links_kb_per_s[src][dst] * observed_links)
                               for src, dst, size in incoming + outgoing)
                compute = task.compute_workload / (self._lane_rate(node) * self.capacity_ratios[node])
                mask[row, node] = True
                pairs.append((index, task_id, node))
                indices.append((index, self.task_indices[index][task_id]))
                eft.append(transfer + compute)
                features.append([
                    compute / ref, transfer / ref, remaining / ref,
                    (self.now - request.arrival) / ref, task.compute_workload / 5e9,
                    self._lane_rate(node) / 20e9, self.occupied[node] / resource.slots,
                    self.capacity_ratios[node], float(resource.kind == "edge"),
                    float(node == request.origin),
                ])
        if not pairs:
            return None
        total_slots = sum(node.slots for node in nodes)
        state = np.array([
            len(self.active) / 8, len(ready) / 16, len(pairs) / (16 * len(nodes)),
            sum(self.occupied) / total_slots, self._on_time / max(1, len(self.results)),
            self._resident_weight / 8, self.now - self.last_decision,
            float(self.capacity_ratios.mean()), observed_links,
            len(self.results) / max(1, len(self.results) + len(self.active)),
        ], dtype=np.float32)
        return Snapshot(self.now, state, ready, mask, tuple(pairs), np.asarray(indices),
                        np.asarray(features, dtype=np.float32), np.asarray(eft, dtype=np.float64),
                        (perf_counter() - start) * 1000,
                        tuple((node.kind, node.cycles_per_second, node.slots, free,
                               float(estimate)) for node, free, estimate in
                              zip(nodes, self.occupied, self.capacity_ratios)))

    def seek_decision(self):
        """Advance to the next dispatch boundary or drain all events."""
        feedback = Feedback()
        start_integral = self._resident_integral
        # Always process arrivals, releases and deadlines at this time first.
        if self._events and self._events[0][0] == self.now:
            self._advance(feedback)
        snapshot = self._snapshot()
        while snapshot is None and self._events:
            self.wait_events += 1
            self._advance(feedback)
            snapshot = self._snapshot()
        feedback.residence_integral = self._resident_integral - start_integral
        if not self._events and snapshot is None and self.active:
            raise AssertionError("Active request has no pending terminal event")
        return snapshot, feedback

    def _link_factor(self):
        if self.trace.scenario.regime in ("link_shift", "joint"):
            return self.trace.scenario.link_step
        return 1.0

    def _service_end(self, start, base_seconds, factor):
        """Integrate the exogenous rate step, including in-flight work."""
        change = self.trace.change_time
        if start >= change:
            return start + base_seconds / factor
        time_before = change - start
        if base_seconds <= time_before:
            return start + base_seconds
        return change + (base_seconds - time_before) / factor

    def dispatch(self, pair, behavior_version):
        index, task_id, node = pair
        workflow = self.active.get(index)
        if workflow is None or task_id not in workflow.tasks or not 0 <= node < len(self.trace.nodes):
            raise HardConstraintError(f"Unknown task or node: {pair}")
        request = self.trace.requests[index]
        route = self._route(request, workflow, task_id, node)
        if route is None or self.now >= request.deadline:
            raise HardConstraintError(f"Unavailable input, task, or service slot: {pair}")
        incoming, outgoing = route
        regime = self.trace.scenario.regime
        wire = []

        def transfer(start, routes):
            for src, dst, size in routes:
                end = self._service_end(start, size / self.trace.links_kb_per_s[src][dst], self._link_factor())
                wire.append((src, dst, size, end - start))
                start = end
            return start

        cpu_start = transfer(self.now, incoming)
        task = workflow.tasks[task_id]
        noise = self.trace.rate_noise[index, self.task_indices[index][task_id], node]
        factor = 0.7 if regime in ("capacity_drop", "joint") and self.trace.nodes[node].kind == "edge" else 1.0
        cpu_end = self._service_end(cpu_start, task.compute_workload / (self._lane_rate(node) * noise), factor)
        end = transfer(cpu_end, outgoing)
        attempt = self.attempts.get((index, task_id), 0) + 1
        valid = (index, task_id, node, attempt) not in self.trace.faults
        job = Job(index, task_id, node, behavior_version, attempt, self.now, cpu_start, cpu_end, end,
                  sum(delta for _, _, _, delta in wire), sum(kb for _, _, kb, _ in wire), tuple(wire), valid)
        workflow.mark_task_running(task_id, node, self.now)
        self.last_decision = self.now
        self.attempts[index, task_id] = attempt
        self.occupied[node] += 1
        self._push(job.end, 0, "finish", job)
