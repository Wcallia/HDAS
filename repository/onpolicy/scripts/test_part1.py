import sys
import os
# Add the project root to sys.path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from onpolicy.envs.my.dag_generator import DAGGenerator
from onpolicy.envs.my.critical_path import compute_critical_path, get_urgency_scores
from onpolicy.envs.my.dag_workflow import WorkflowManager
from onpolicy.envs.my.dag_mask import compute_dag_mask
import numpy as np

print("=" * 60)
print("Part 1 Smoke Test")
print("=" * 60)

# --- Test 1: DAG Generator ---
print("\n[1] DAG Generator")
gen = DAGGenerator(seed=42)
for dag_type in ['pipeline', 'fork_join', 'tree', 'general']:
    wf = gen.generate_workflow(dag_type, 8, workflow_id=f"test-{dag_type}")
    print(f"  {dag_type:10s}: nodes={wf.dag.number_of_nodes()}, "
          f"edges={wf.dag.number_of_edges()}, "
          f"deadline={wf.deadline:.3f}s, "
          f"ready_tasks={len(wf.get_ready_tasks())}")
print("  [OK]")

# --- Test 2: Critical Path ---
print("\n[2] Critical Path Analysis")
wf = gen.generate_workflow('fork_join', 6, workflow_id="cp-test")
exec_times = {tid: t.compute_workload / 20e9 for tid, t in wf.tasks.items()}
cp, est, lst = compute_critical_path(wf.dag, exec_times)
print(f"  Critical path: {cp}")
print(f"  EST: {dict(list(est.items())[:3])}...")
print(f"  LST: {dict(list(lst.items())[:3])}...")
urgency = get_urgency_scores(wf.dag, exec_times, wf.deadline)
print(f"  Urgency scores: {dict(list(urgency.items())[:3])}...")
print("  [OK]")

# --- Test 3: Workflow Manager ---
print("\n[3] Workflow Manager")
wm = WorkflowManager()
for i in range(3):
    wf = gen.generate_random_workflow(workflow_id=wm.next_workflow_id())
    wm.add_workflow(wf)
print(f"  Active workflows: {wm.get_stats()['active']}")
ready = wm.get_all_ready_tasks()
print(f"  Total ready tasks: {len(ready)}")
# Simulate completing some tasks
for wf in wm.active_workflows.values():
    for t in wf.get_ready_tasks()[:2]:
        wf.mark_task_running(t.task_id, placement=1)
        wf.mark_task_finished(t.task_id, finish_time=1.0)
wm.cleanup_finished()
print(f"  After partial completion: active={wm.get_stats()['active']}, completed={wm.get_stats()['completed']}")
print("  [OK]")

# --- Test 4: DAG Action Mask ---
print("\n[4] DAG Action Mask")
base_mask = np.array([1, 1, 1, 0, 1, 1])  # local + 4 edges + 1 cloud
wf = gen.generate_workflow('pipeline', 4, workflow_id="mask-test")
ready = wf.get_ready_tasks()
if ready:
    mask = compute_dag_mask(
        base_mask=base_mask,
        subtask=ready[0],
        workflow=wf,
        num_servers=4,
        num_clouds=1,
        server_loads=[0.5, 0.9, 0.3, 0.7],
        load_threshold=0.8,
    )
    print(f"  Base mask:    {base_mask}")
    print(f"  Refined mask: {mask}")
print("  [OK]")

# --- Test 5: CloudServer import ---
print("\n[5] CloudServer Class")
from onpolicy.envs.my.core import CloudServer
cloud = CloudServer(freq=30e9, cloud_latency=0.03)
print(f"  freq={cloud.freq:.0e}, latency={cloud.cloud_latency}s, "
      f"com_range={cloud.com_range}, type={cloud.type}")
print("  [OK]")

print("\n" + "=" * 60)
print("ALL PART 1 TESTS PASSED!")
print("=" * 60)
