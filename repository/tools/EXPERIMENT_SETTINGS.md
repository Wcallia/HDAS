# Settings boundary

Canonical environment for this revision: Python 3.10.9, torch 2.7.0, Gym 0.26.2;
see requirements_revision.txt. The legacy 2020 dependency list is preserved in
requirements_legacy_20261023.txt. No environment package installation was needed.
Optional baseline stubs now import Gym, not Gymnasium under the Gym module name.

All MEC methods eventually use MecWorld.update_conn_state (physical availability)
and update_agent_action_state (least-violating repair). This applies regardless
of use_dag_mask. HEFT and Cloud-Greedy prechecks now use the same repair helper.
PPO and DQN use the returned available_actions in their probability/Q selection.
Physical feasibility includes reachability and faults; optional DAG/load rules
are separate. Legacy Adapted MADQN scripts lock zero clouds, five actions and
use_dag_mask=False. They inherit physical masks and runtime repair but are NOT
protocol-equivalent to the new six-action, one-cloud small study. Their locked
experiment definitions have not been silently relabelled as comparable runs.
VD-MADQN / basic / IDQN variants also route through MECEnv; legacy scripts that
modify sys.path to an external checkout must have that checkout verified before
use. evaluated_legacy remains read-only and is outside this runtime guarantee.

Batch files honor an already-defined PYTHON_EXE. Top-level defaults resolve
../../.venv_hdas/Scripts/python.exe relative to the batch file. Old batch suites
retain their old experiment definitions; use tools/revision_experiment.py for
the new controlled study. It writes explicit JSONL/NPZ because the bundled
tensorboardX shim is a no-op.

Meta-controller updates now execute independently of wandb logging. Its alpha
correlation loss and auxiliary beta action are unchanged and remain theoretical
limitations; this repair is not a new validation of their algorithmic basis.
