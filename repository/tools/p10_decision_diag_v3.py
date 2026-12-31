"""P10 v3: pre-step snapshots, confirmed by immutable execution records after step.
No RNG, policy calls, or environment writes. Raw v1 logger reused for snapshot only.
"""
import json
from dataclasses import asdict
from p10_decision_diag import P10Logger as SnapshotLogger, candidate_snapshot, critical_path_info


class P10Logger(SnapshotLogger):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.snapshots = {}
        self.confirmed = {}
        self.background = []
        self.coverage = {}
        self._agent_prestep = {}

    def maybe_log(self, **kw):
        world = kw['world']
        aid = kw['aid']
        agent = world.agents[aid]
        task = getattr(agent, 'task', None)
        owner = getattr(task, 'owner', None)
        cands = candidate_snapshot(world, agent, kw['avail'])

        # Keep decision-time snapshot for each agent at this slot
        self._agent_prestep[aid] = {
            'slot': int(kw['slot']),
            'world_time': float(world.time),
            'now': float(world.time) * float(world.slot_time),
            'agent_id': int(aid),
            'action': int(kw['action']),
            'avail': kw['avail'],
            'probs': kw.get('probs'),
            'heft_action': kw.get('heft_action'),
            'candidates': cands,
            'owner': None if owner is None else asdict(owner),
        }

        # Inflight actions are not new placement decisions.
        if owner is not None and owner.kind == 'dag' and getattr(task, 'submission_id', None) is None:
            key = (str(owner.workflow), str(owner.subtask))
            self._seen_dag.discard(key)
            before = len(self.rows)
            super().maybe_log(**kw)
            if len(self.rows) > before:
                row = self.rows.pop()
                row['owner'] = asdict(owner)
                row['decision_snapshot_phase'] = 'pre_env_step'
                row['eft_source'] = 'read_only_projector_current_state_not_policy_input'
                row['missing_fields'] = ['local_queue_load', 'cloud_backhaul_channel_state']
                self.snapshots[key] = row
        else:
            category = ('dag_inflight_ignored_action' if owner is not None and owner.kind == 'dag'
                        else 'background_bound_action' if owner is not None and owner.kind == 'background'
                        else 'idle_no_bound_owner')
            self.non_dag_rows.append(dict(
                test_seed=self.test_seed, slot=kw['slot'], agent=aid,
                category=category, action=kw['action'],
                owner=None if owner is None else asdict(owner)
            ))

    def confirm(self, world):
        # Records persist even if local completion clears agent.task within this step.
        for sid, rec in world.execution.records.items():
            owner = rec['owner']
            if owner.kind != 'dag':
                continue
            key = (str(owner.workflow), str(owner.subtask))
            if key in self.confirmed:
                continue

            snap = self.snapshots.get(key)
            if snap is None:
                # Mid-step assignment (e.g. initial arrival in slot 1 before preassignment)
                agent_id = rec['agent']
                pst = self._agent_prestep.get(agent_id)
                if pst is not None and pst['slot'] == rec['admitted_slot']:
                    cands = pst['candidates']
                    wf = world.workflow_manager.active_workflows.get(owner.workflow)
                    if wf is None:
                        for cw in getattr(world.workflow_manager, 'completed_workflows', []):
                            if str(cw.workflow_id) == str(owner.workflow):
                                wf = cw
                                break
                    st = wf.tasks.get(owner.subtask) if wf is not None else None
                    now = pst['now']
                    abs_dl = float(wf.create_time + wf.deadline) if wf is not None else 0.0
                    rem_dl = abs_dl - now
                    compute = float(getattr(st, 'compute_workload', rec.get('computation', 0.0)) or 0.0)

                    edge_cands = [c for c in cands if c['kind'] == 'edge' and c['available'] and c['eft'] is not None]
                    cloud_cands = [c for c in cands if c['kind'] == 'cloud' and c['available'] and c['eft'] is not None]
                    best_edge = min(edge_cands, key=lambda c: c['eft']) if edge_cands else None
                    best_cloud = min(cloud_cands, key=lambda c: c['eft']) if cloud_cands else None
                    edge_faster_than_cloud = (best_edge is not None and best_cloud is not None and best_edge['eft'] < best_cloud['eft'] - 1e-12)
                    edge_ontime = (best_edge is not None and best_edge['finish_abs'] is not None and best_edge['finish_abs'] <= abs_dl + 1e-9)

                    row = {
                        'category': 'dag_first_submit',
                        'test_seed': self.test_seed,
                        'method': self.method,
                        'training_seed': self.training_seed,
                        'scenario': self.scenario,
                        'slot': int(pst['slot']),
                        'world_time': float(pst['world_time']),
                        'now': now,
                        'agent_id': int(agent_id),
                        'workflow_id': str(owner.workflow),
                        'subtask_id': str(owner.subtask),
                        'owner_agent_preferred': getattr(wf, 'preferred_agent_id', None) if wf else None,
                        'remaining_deadline': rem_dl,
                        'abs_deadline': abs_dl,
                        'create_time': float(wf.create_time) if wf else None,
                        'deadline_relative': float(wf.deadline) if wf else None,
                        'compute_workload': compute,
                        'critical_path': critical_path_info(wf, st),
                        'candidates': cands,
                        'hdas_or_policy_action': pst['action'] if self.method != 'heft' else None,
                        'action_probs': pst.get('probs'),
                        'heft_action': pst.get('heft_action'),
                        'actual_action': int(rec['target']),
                        'proposed_action': int(pst['action']),
                        'edge_faster_than_cloud': bool(edge_faster_than_cloud),
                        'best_edge_ontime': bool(edge_ontime),
                        'edge_faster_and_ontime': bool(edge_faster_than_cloud and edge_ontime),
                        'chose_cloud': any(c['action'] == rec['target'] and c['kind'] == 'cloud' for c in cands),
                        'chose_edge': any(c['action'] == rec['target'] and c['kind'] == 'edge' for c in cands),
                        'chose_local': any(c['action'] == rec['target'] and c['kind'] == 'local' for c in cands),
                        'owner': asdict(owner),
                        'decision_snapshot_phase': 'initial_arrival_mid_step_submission',
                        'eft_source': 'read_only_projector_current_state_not_policy_input',
                        'missing_fields': ['local_queue_load', 'cloud_backhaul_channel_state'],
                        'submission_id': sid,
                        'submission_owner': asdict(owner),
                        'submission_slot': rec['admitted_slot'],
                        'submitted_target': rec['target'],
                        'outcome': None,
                        'subtask_final_status': None,
                    }
                    # Discard the background row since this decision actually submitted a DAG subtask
                    self.non_dag_rows = [r for r in self.non_dag_rows if not (r.get('slot') == pst['slot'] and r.get('agent') == agent_id and r.get('category') == 'background_bound_action')]
                    self.confirmed[key] = row
                    continue

            if snap is None:
                continue
            row = dict(snap)
            row.update(
                submission_id=sid,
                submission_owner=asdict(owner),
                submission_slot=rec['admitted_slot'],
                submitted_target=rec['target'],
            )
            row['proposed_action'] = row['actual_action']
            row['actual_action'] = int(rec['target'])
            for kind in ['local', 'edge', 'cloud']:
                row['chose_' + kind] = any(c['action'] == rec['target'] and c['kind'] == kind for c in row['candidates'])
            self.confirmed[key] = row

    def attach_outcomes(self, world, admitted_workflows):
        self.confirm(world)
        self.rows = list(self.confirmed.values())
        all_tasks = []
        for wf in admitted_workflows:
            for tid, t in wf.tasks.items():
                key = (str(wf.workflow_id), str(tid))
                row = self.confirmed.get(key)
                status = str(t.status)
                outcome = ('on_time' if float(t.finish_time) <= float(wf.create_time + wf.deadline) + 1e-9 else 'late') if status in ('finished', 'completed') else ('failed' if status == 'failed' else 'unfinished')
                if row is None:
                    all_tasks.append(dict(
                        category='dag_never_submitted',
                        test_seed=self.test_seed,
                        workflow_id=key[0],
                        subtask_id=key[1],
                        subtask_final_status=status,
                        outcome=outcome,
                    ))
                else:
                    row.update(
                        outcome=outcome,
                        subtask_final_status=status,
                        task_finish_time=float(t.finish_time),
                        workflow_success=bool(wf.is_complete() and wf.get_makespan() <= wf.deadline),
                        workflow_completed=bool(wf.is_complete()),
                        workflow_status=str(wf.status),
                    )
        self.non_dag_rows.extend(all_tasks)
        ledger = {(str(r['owner'].workflow), str(r['owner'].subtask)) for r in world.execution.records.values() if r['owner'].kind == 'dag'}
        missing = ledger - set(self.confirmed)
        self.coverage = dict(
            test_seed=self.test_seed,
            ledger_unique_dag_submits=len(ledger),
            confirmed=len(self.confirmed),
            missing_snapshot_keys=sorted(missing),
            missing_submission_id=sum(not r.get('submission_id') for r in self.rows),
            dag_never_submitted=len(all_tasks),
            duplicate_identity=len(self.rows) - len(set((r['workflow_id'], r['subtask_id']) for r in self.rows)),
        )
        assert not missing, self.coverage
        assert self.coverage['duplicate_identity'] == 0

    def flush(self):
        super().flush()
        path = self.evaluation_dir / ('p10_coverage_seed%d.json' % self.test_seed)
        path.write_text(json.dumps(self.coverage, indent=2), encoding='utf-8')
