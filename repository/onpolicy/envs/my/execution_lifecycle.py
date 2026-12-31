"""DAG execution ownership. No policy, observation or reward definitions here.

Identity is (process-local environment, episode, workflow, subtask, submission).
The run manifest namespaces identities across processes. No RNG is consumed.
Queue objects remain in their original resource scheduler; this ledger owns
delivery and cancellation, not CPU allocation.
"""
from dataclasses import asdict, dataclass
from itertools import count
import math

from .task_queue import ComputeTask, TaskStatus

_ENV_IDS = count()


@dataclass(frozen=True)
class Owner:
    episode: str
    workflow: str
    subtask: str
    kind: str


class ExecutionLifecycle:
    version = 'P0.2-nonpreemptive'

    def __init__(self, world):
        self.world = world
        self.environment_id = next(_ENV_IDS)
        self.episode_number = 0
        self.records = {}
        self.events = []
        self.history = []
        self._sequence = 0
        self._background_sequence = 0

    def emit(self, event, **fields):
        self.events.append(dict(event=event, slot=int(self.world.time), **fields))

    def reset(self):
        if self.episode_number:
            for record in list(self.records.values()):
                self.cancel(record, 'episode_reset')
            self.history.append(self.audit())
        self.episode_number += 1
        self.episode = f'env{self.environment_id}:ep{self.episode_number}'
        self.records = {}
        self.events = []
        self._sequence = 0
        self._background_sequence = 0
        for agent in self.world.agents:
            agent.task = None
            agent.pending_offload_task_id = None
            agent.pending_server_id = None
            agent._execution_ledger = self

    def _clear_pointer(self, agent):
        agent.pending_offload_task_id = None
        agent.pending_server_id = None
        agent.state.time_cur = 0.0
        agent.state.energy_cur = 0.0
        agent.last_comm_time = 0.0

    def bind(self, agent, subtask=None, workflow=None):
        from .core import Task
        old = getattr(agent.task, 'submission_id', None)
        if old is not None:
            self.cancel(self.records[old], 'new_owner_binding')
        self._clear_pointer(agent)
        task = Task(agent.name, self.world.time, task_type=self.world._sample_task_type())
        task.input_data = self.world.task_input_size
        if workflow is None:
            self._background_sequence += 1
            owner = Owner(self.episode, '__background__',
                          f'agent{agent.id}:{self._background_sequence}', 'background')
        else:
            owner = Owner(self.episode, str(workflow.workflow_id), str(subtask.task_id), 'dag')
            task.exe_data = float(subtask.compute_workload)
            # P0 deliberately retains the frozen full-relative-deadline rule.
            task.delay_tol = float(workflow.deadline)
        task.owner = owner
        task.submission_id = None
        agent.task = task
        self.emit('bind', owner=asdict(owner), agent_id=agent.id,
                  computation=task.exe_data, deadline=task.delay_tol)
        return task

    def prepare(self, agent):
        if agent.task is None or agent.task._state in (2, 3):
            if agent.id in self.world._current_agent_subtasks:
                raise AssertionError('terminal Task remains bound to a live DAG subtask')
            self.bind(agent)
        task = agent.task
        agent.state.task_i_s = task.input_data
        agent.state.task_e_s = task.exe_data
        agent.state.task_delay_tol = float(task.delay_tol)
        agent.state.task_type = task.type
        agent.state.task_q_left = 0

    def is_inflight(self, agent):
        """True while this agent's current Task has a live (non-retired) submission."""
        task = getattr(agent, 'task', None)
        if task is None:
            return False
        sid = getattr(task, 'submission_id', None)
        if not sid:
            return False
        record = self.records.get(sid)
        return record is not None and not record['retired']

    def begin(self, agent, target):
        # P0.2 non-preemptive rule (diagnosis): after the first placement for this
        # Task/owner, lock the target until terminal. Later actions that ask for a
        # different target are ignored (audited), not cancelled-and-resubmitted.
        # Stale-request cancel remains on new_owner_binding / workflow_terminal /
        # episode_reset only.
        task = agent.task
        previous = self.records.get(getattr(task, 'submission_id', None))
        if previous is not None and not previous['retired']:
            if int(previous['target']) != int(target):
                self.emit('ignored_rebind', submission_id=previous['id'],
                          owner=asdict(previous['owner']), agent_id=agent.id,
                          locked_target=int(previous['target']),
                          requested_target=int(target))
            return previous['id']
        self._sequence += 1
        owner = task.owner
        sid = f'{owner.episode}:{owner.workflow}:{owner.subtask}:submission{self._sequence}'
        task.submission_id = sid
        record = dict(id=sid, owner=owner, agent=agent.id, target=int(target),
                      admitted_slot=int(self.world.time), computation=float(task.exe_data),
                      deadline=float(task.delay_tol), job=None, retired=False,
                      consumed=False, cancellation=None, communication_time=0.0)
        assert sid not in self.records
        self.records[sid] = record
        self.emit('submit', submission_id=sid, owner=asdict(owner), agent_id=agent.id,
                  target=int(target), computation=record['computation'], deadline=record['deadline'])
        return sid

    def attach(self, job, target):
        record = self.records[job.task_id]
        assert record['job'] is None, 'duplicate insertion of one submission'
        assert record['target'] == target and record['owner'] == job.owner
        assert math.isclose(record['computation'], job.computation_requirement, rel_tol=1e-12)
        assert job.max_tolerance_delay == math.ceil(record['deadline'] / self.world.slot_time)
        record['job'] = job

    def cancel(self, record, reason):
        if record['retired']:
            return
        job = record['job']
        if job is not None:
            # Cancel unserved cycles immediately. Already used CPU and reserved
            # backhaul time are not refunded; a cancelled transfer may retain a
            # reservation gap until _link_free_t (conservative, explicit rule).
            for server in self.world.servers + self.world.clouds:
                for queue in server.priority_server.priority_queues.values():
                    queue[:] = [item for item in queue if item['task'] is not job]
                if hasattr(server, 'batch_buffer'):
                    server.batch_buffer[:] = [item for item in server.batch_buffer if item['task'] is not job]
                    server.batch_processing[:] = [item for item in server.batch_processing if item is not job]
            if job.status not in (TaskStatus.COMPLETED, TaskStatus.FAILED):
                job.status = TaskStatus.CANCELLED
        record['retired'] = True
        record['cancellation'] = reason
        self.emit('cancel', submission_id=record['id'], owner=asdict(record['owner']), reason=reason,
                  processed=0.0 if job is None else job.processed_computation,
                  discarded=record['computation'] if job is None else job.remaining_computation)

    def consume(self, agent, job):
        """Return False on a replayed/foreign event; never touch its proposed recipient."""
        record = self.records.get(job.task_id)
        valid = (record is not None and not record['retired'] and not record['consumed']
                 and record['job'] is job and record['owner'] == job.owner
                 and getattr(agent.task, 'owner', None) == job.owner
                 and getattr(agent.task, 'submission_id', None) == job.task_id
                 and record['agent'] == agent.id)
        if not valid:
            self.emit('rejected_terminal', submission_id=job.task_id, recipient_agent=agent.id)
            return False
        assert job.status in (TaskStatus.COMPLETED, TaskStatus.FAILED)
        pair = self.world._current_agent_subtasks.get(agent.id)
        if record['owner'].kind == 'dag':
            assert pair is not None
            subtask, workflow = pair
            assert (str(workflow.workflow_id), str(subtask.task_id)) == (job.owner.workflow, job.owner.subtask)
        record['consumed'] = True
        record['retired'] = True
        failed = job.status == TaskStatus.FAILED
        agent.task._state = 3 if failed else 2
        self.emit('terminal', submission_id=job.task_id, owner=asdict(job.owner),
                  agent_id=agent.id, target=record['target'], failed=failed,
                  queue_created=job.creation_slot, queue_completed=job.completion_slot,
                  processed=job.processed_computation, remaining=job.remaining_computation)
        self.world.update_workflow_state(agent, task_finished=not failed, task_failed=failed)
        return True

    def finish_local(self, agent, failed):
        sid = self.begin(agent, 0)
        job = ComputeTask(sid, str(agent.id), agent.task.exe_data,
                          math.ceil(agent.task.delay_tol / self.world.slot_time),
                          int(self.world.time), 1.0, owner=agent.task.owner)
        self.attach(job, 0)
        # Preserve C0's instantaneous local-completion model, including late failures.
        job.processed_computation = job.computation_requirement
        job.remaining_computation = 0.0
        job.status = TaskStatus.FAILED if failed else TaskStatus.COMPLETED
        job.completion_slot = int(self.world.time)
        self.consume(agent, job)

    def poll(self):
        for agent in self.world.agents:
            record = self.records.get(getattr(agent.task, 'submission_id', None))
            if record is None or record['retired'] or record['target'] == 0:
                continue
            job = record['job']
            if job.status not in (TaskStatus.COMPLETED, TaskStatus.FAILED):
                continue
            # Resolve by immutable submission and target, never by current action.
            agent.pending_server_id = record['target']
            agent.pending_offload_task_id = record['id']
            agent.task.offloading_target = 'cloud' if record['target'] > self.world.num_servers else 'edge'
            if job.status == TaskStatus.COMPLETED:
                agent.state.time_cur = record['communication_time'] + job.time_total
                if record['target'] <= self.world.num_servers:
                    prev = int(agent.state.offload_prev_t or 0)
                    if prev and prev != record['target']:
                        agent.state.time_cur += agent.task.exe_data * self.world.context_delay_number
                agent.state.energy_cur += job.energy_total
                agent.state.epi_energy = agent.state.energy_cur
                agent.task.cost_total = job.cost_total
            else:
                agent.state.time_cur = job.max_tolerance_delay * self.world.slot_time
            self.world._ended_agents_ids_step.append(agent.id)
            self.consume(agent, job)

    def workflow_terminal(self, workflow):
        if not (workflow.is_complete() or workflow.is_failed()):
            return
        for agent in self.world.agents:
            pair = self.world._current_agent_subtasks.get(agent.id)
            if pair is not None and pair[1] is workflow:
                record = self.records.get(getattr(agent.task, 'submission_id', None))
                if record is not None:
                    self.cancel(record, 'workflow_terminal')
                agent.task._state = 3
                self._clear_pointer(agent)
                del self.world._current_agent_subtasks[agent.id]

    def audit(self):
        live = []
        for server in self.world.servers + self.world.clouds:
            live += [item['task'] for q in server.priority_server.priority_queues.values() for item in q]
            if hasattr(server, 'batch_buffer'):
                live += [item['task'] for item in server.batch_buffer] + list(server.batch_processing)
        ids = [j.task_id for j in live]
        assert len(ids) == len(set(ids)), 'duplicate queue submission'
        for job in live:
            record = self.records[job.task_id]
            assert record['job'] is job and not record['retired']
            assert record['owner'] == job.owner
        submitted = processed = queued = discarded = 0.0
        worst = 0.0
        for record in self.records.values():
            submitted += record['computation']
            job = record['job']
            assert job is not None, 'submission was not inserted or locally executed'
            p, r = job.processed_computation, job.remaining_computation
            error = abs(record['computation'] - p - r)
            worst = max(worst, error)
            assert error <= max(1e-5, record['computation'] * 1e-12), 'computation not conserved'
            assert p >= 0 and r >= 0
            processed += p
            if record['retired']:
                discarded += r
                assert job.task_id not in ids
            else:
                queued += r
                assert job.task_id in ids, 'live request lost from queue'
        terminal_ids = [e['submission_id'] for e in self.events if e['event'] == 'terminal']
        assert len(terminal_ids) == len(set(terminal_ids)), 'terminal consumed twice'
        return dict(version=self.version, episode=self.episode, submissions=len(self.records),
                    background_submissions=sum(r['owner'].kind == 'background' for r in self.records.values()),
                    terminals=len(terminal_ids), owner_mismatches=0, duplicate_submissions=0,
                    duplicate_terminals=0, submitted_cycles=submitted, processed_cycles=processed,
                    queued_cycles=queued, discarded_cycles=discarded, max_job_balance_error=worst,
                    aggregate_balance_error=abs(submitted-processed-queued-discarded))


def reset_execution(world):
    if not world._use_dag:
        return
    if not hasattr(world, 'execution'):
        world.execution = ExecutionLifecycle(world)
    world.execution.reset()
