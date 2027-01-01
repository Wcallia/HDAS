"""Immutable simulation inputs shared across the scheduling methods."""

from dataclasses import dataclass
from math import isfinite

import networkx as nx
import numpy as np

from onpolicy.envs.my.dag_generator import DAGGenerator


REGIMES = ("stable", "load_step", "capacity_drop", "link_shift", "joint")
STRUCTURES = ("pipeline", "fork_join", "general")
ROLE_IDS = {"offline": 1, "development": 2, "screen": 3, "test": 4, "smoke": 5}


@dataclass(frozen=True)
class Scenario:
    tasks: int
    nodes: int
    structure: str
    load: float
    regime: str
    requests: int
    deadline_multiple: float
    arrival_step: float = 1.5
    link_step: float = 0.5

    def __post_init__(self):
        if self.tasks < 3 or self.nodes < 2 or self.requests < 4:
            raise ValueError("At least 3 tasks, 2 nodes and 4 requests are required")
        if self.structure not in STRUCTURES or self.regime not in REGIMES:
            raise ValueError("Unknown DAG structure or operating regime")
        for value in (self.load, self.deadline_multiple, self.arrival_step, self.link_step):
            if not isfinite(value) or value <= 0:
                raise ValueError("Scenario rates and multipliers must be finite and positive")


@dataclass(frozen=True)
class Node:
    kind: str
    cycles_per_second: float
    slots: int = 1


@dataclass(frozen=True)
class Request:
    index: int
    arrival: float
    origin: int
    deadline: float
    reference_seconds: float
    graph: nx.DiGraph
    order: tuple[str, ...]
    payload_kb: float


@dataclass(frozen=True)
class Trace:
    seed: tuple[int, ...]
    role: str
    scenario: Scenario
    nodes: tuple[Node, ...]
    links_kb_per_s: tuple[tuple[float, ...], ...]
    requests: tuple[Request, ...]
    change_time: float
    early_end: float
    # Realized service-rate factors indexed by request, task and node. The
    # scheduler never receives this array. Shared between methods in a pair.
    rate_noise: np.ndarray
    faults: frozenset[tuple[int, str, int, int]] = frozenset()

    def window(self, arrival):
        if arrival < self.change_time:
            return "before"
        if arrival < self.early_end:
            return "early"
        return "after"


def trace_seed(master, role, *indices):
    return (int(master), ROLE_IDS[role], *(int(index) for index in indices))


def nominal_resources(count):
    # Configured simulation capacities in cycles/s, not hardware measurements.
    # Keep the legacy 20 GHz aggregate edge-rate anchor (core.py) and use two
    # synthetic device and edge classes to model heterogeneity. A lane's
    # service rate is node capacity divided by its number of service slots.
    devices = count // 2
    nodes = tuple(
        Node("device", (4.0 + 2.0 * (index % 2)) * 1e9)
        if index < devices else Node("edge", (16.0 + 4.0 * (index % 2)) * 1e9)
        for index in range(count)
    )
    # Service-level transfer rates, without a radio model. Devices have no
    # direct path to other devices. Transfers involving edges are reachable.
    links = tuple(tuple(
        0.0 if source == dest or source < devices and dest < devices
        else 16_000.0 if source >= devices and dest >= devices else 4_000.0
        for dest in range(count)
    ) for source in range(count))
    return nodes, links


def reference_duration(graph, order, nodes, links, origin):
    """No inter-request competition. Fixed single-edge reference, fastest lane."""
    edge = max(
        (index for index, node in enumerate(nodes) if node.kind == "edge"),
        key=lambda index: nodes[index].cycles_per_second / nodes[index].slots,
    )
    lane_rate = nodes[edge].cycles_per_second / nodes[edge].slots
    total = 0.0
    for task in order:
        attrs = graph.nodes[task]
        total += attrs["compute_workload"] / lane_rate
        if graph.in_degree(task) == 0:
            total += attrs["input_size"] / links[origin][edge]
        if graph.out_degree(task) == 0:
            total += attrs["output_size"] / links[edge][origin]
    return total


def make_trace(scenario: Scenario, seed: tuple[int, ...], role: str) -> Trace:
    if seed[1] != ROLE_IDS[role]:
        raise ValueError("The trace seed must identify its data role")
    arrival_seed, dag_seed, task_seed, noise_seed = np.random.SeedSequence(seed).spawn(4)
    arrival_rng = np.random.default_rng(arrival_seed)
    task_rng = np.random.default_rng(task_seed)
    generator = DAGGenerator(seed=int(dag_seed.generate_state(1)[0]))
    generate = {
        "pipeline": generator.generate_pipeline,
        "fork_join": generator.generate_fork_join,
        "general": generator.generate_general,
    }[scenario.structure]
    nodes, links = nominal_resources(scenario.nodes)
    nominal_arrival_rate = scenario.load * sum(node.cycles_per_second for node in nodes)
    nominal_arrival_rate /= scenario.tasks * np.mean(generator.compute_range)
    time = 0.0
    requests = []
    first_change = scenario.requests // 3
    for index in range(scenario.requests):
        phase_rate = nominal_arrival_rate
        if index >= first_change and scenario.regime in ("load_step", "joint"):
            phase_rate *= scenario.arrival_step
        time += float(arrival_rng.exponential(1.0 / phase_rate))
        origin = int(task_rng.integers(0, scenario.nodes // 2))
        graph = generate(scenario.tasks)
        order = tuple(nx.topological_sort(graph))
        for task in order:
            graph.nodes[task]["edge_only"] = bool(task_rng.random() < 0.20)
        # Preserve node and edge attributes and prevent topology changes.
        nx.freeze(graph)
        reference = reference_duration(graph, order, nodes, links, origin)
        payload = sum(graph.nodes[task]["input_size"] + graph.nodes[task]["output_size"]
                      for task in order)
        requests.append(Request(index, time, origin, time + scenario.deadline_multiple * reference,
                                reference, graph, order, payload))
    noise = np.random.default_rng(noise_seed).uniform(
        0.9, 1.1, (scenario.requests, scenario.tasks, scenario.nodes)
    )
    noise.flags.writeable = False
    return Trace(seed, role, scenario, nodes, links, tuple(requests),
                 requests[first_change].arrival, requests[2 * scenario.requests // 3].arrival, noise)
