# -*- coding: utf-8 -*-
"""Synthetic tests for t181u predicates, pairing units, accounting, and hook order."""
from __future__ import annotations

import sys
import unittest
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

DOC = Path(__file__).resolve().parent
if str(DOC) not in sys.path:
    sys.path.insert(0, str(DOC))

from common import N_EPISODES, SEED_END, SEED_START, seed_occupied, stream_collision
from t181u_lib import (
    apply_decode_flags,
    classify_workflow,
    correspondence_majority,
    episode_wsr,
    flip_accounting,
    followup_gate,
    paired_t_ci,
    per_input_dAE,
    per_input_dI,
    should_intervene_submit,
)


class TestPredicates(unittest.TestCase):
    def test_prearrival_background_eligible(self):
        self.assertTrue(should_intervene_submit(False, False, "background", 0, False))

    def test_after_first_dag_not_eligible(self):
        self.assertFalse(should_intervene_submit(True, False, "background", 0, False))

    def test_inflight_not_eligible(self):
        self.assertFalse(should_intervene_submit(False, True, "background", 0, False))

    def test_dag_bound_not_eligible(self):
        self.assertFalse(should_intervene_submit(False, False, "dag", 0, True))
        self.assertFalse(should_intervene_submit(False, False, "background", 0, True))

    def test_terminal_not_eligible(self):
        self.assertFalse(should_intervene_submit(False, False, "background", 2, False))
        self.assertFalse(should_intervene_submit(False, False, "background", 3, False))

    def test_unbound_is_not_forced_idle(self):
        # Eligibility authorizes a placement substitute, not an idle conversion.
        self.assertTrue(should_intervene_submit(False, False, "background", 0, False))
        flags = apply_decode_flags(5, 3)
        self.assertEqual(flags["local"], 0)
        self.assertFalse(flags["offload_to_cloud"])
        self.assertEqual(flags["cur_server_id"], 3)
        flags_c = apply_decode_flags(5, 6)
        self.assertTrue(flags_c["offload_to_cloud"])
        self.assertEqual(flags_c["cloud_idx"], 0)


class TestClassifyAndWSR(unittest.TestCase):
    def test_exclusive_classes(self):
        self.assertEqual(classify_workflow({"completed": True, "success": True}), "success")
        self.assertEqual(classify_workflow({"completed": True, "success": False}), "late")
        self.assertEqual(classify_workflow({"completed": False, "status": "failed"}), "failed")
        self.assertEqual(classify_workflow({"completed": False, "status": "running"}), "unfinished")

    def test_wsr_none_on_zero_admitted(self):
        self.assertIsNone(episode_wsr(0, 0))
        self.assertEqual(episode_wsr(1, 2), Fraction(1, 2))


class TestPairingUnits(unittest.TestCase):
    def test_shared_eft_and_equal_weight(self):
        A = [Fraction(1, 2), Fraction(1, 4), Fraction(3, 4), Fraction(1, 5)]
        I = [Fraction(3, 5), Fraction(1, 4), Fraction(4, 5), Fraction(1, 5)]
        E = Fraction(7, 10)
        dI = per_input_dI(I, A)
        dAE = per_input_dAE(A, E)
        # mean of 4 differences, not a 4N stack
        self.assertEqual(dI, (Fraction(3, 5) - Fraction(1, 2) + Fraction(0) + Fraction(1, 20) + Fraction(0)) / 4)
        self.assertEqual(dAE, sum((a - E) for a in A) / 4)

    def test_ci_uses_n_not_4n(self):
        blocks = [0.01] * N_EPISODES
        ci = paired_t_ci(blocks)
        self.assertEqual(ci["n"], N_EPISODES)
        self.assertEqual(ci["df"], N_EPISODES - 1)
        self.assertIn("not 4N", ci["unit"])
        self.assertGreater(ci["ci_low"], 0)


class TestFlipAccounting(unittest.TestCase):
    def test_identity_and_other_outcomes_kept(self):
        eps = [
            {
                "test_seed": 1,
                "admitted_ids_A": ["wf-0", "wf-1", "wf-2"],
                "admitted_ids_I": ["wf-0", "wf-1", "wf-2"],
                "class_A": {"wf-0": "late", "wf-1": "success", "wf-2": "failed"},
                "class_I": {"wf-0": "success", "wf-1": "late", "wf-2": "failed"},
                "wsr_A": Fraction(1, 3),
                "wsr_I": Fraction(1, 3),
            },
            {
                "test_seed": 2,
                "admitted_ids_A": ["wf-0"],
                "admitted_ids_I": ["wf-0"],
                "class_A": {"wf-0": "unfinished"},
                "class_I": {"wf-0": "success"},
                "wsr_A": Fraction(0, 1),
                "wsr_I": Fraction(1, 1),
            },
        ]
        out = flip_accounting(eps)
        self.assertTrue(out["accounting_identity_holds"])
        self.assertEqual(out["counts"]["late_to_success"], 1)
        self.assertEqual(out["counts"]["success_to_late"], 1)
        self.assertEqual(out["counts"]["other_non_success_reclass"], 0)
        self.assertEqual(out["counts"]["unfinished_to_success"], 1)
        # failed stayed failed; not dropped from counts.unchanged or reclass
        self.assertEqual(out["macro_d_I_minus_A"], str((Fraction(0) + Fraction(1)) / 2))

    def test_admission_mismatch_breaks_identity(self):
        out = flip_accounting([{
            "test_seed": 1,
            "admitted_ids_A": ["wf-0"],
            "admitted_ids_I": ["wf-0", "wf-1"],
            "class_A": {"wf-0": "success"},
            "class_I": {"wf-0": "success", "wf-1": "success"},
            "wsr_A": Fraction(1, 1),
            "wsr_I": Fraction(2, 2),
        }])
        self.assertFalse(out["accounting_identity_holds"])
        self.assertEqual(out["counts"]["admission_mismatch_episodes"], 1)


class TestFollowupGate(unittest.TestCase):
    def test_stop_when_ci_includes_zero(self):
        ci = {"n": 40, "df": 39, "mean": 0.002, "ci_low": -0.001, "ci_high": 0.005, "unit": "x"}
        g = followup_gate([0.001, 0.002, 0.003, 0.004], [0.002] * 40, True, True, ci)
        self.assertTrue(g["stop_no_training"])
        self.assertFalse(g["proceed_to_single_factor_optimization"])

    def test_stop_when_one_checkpoint_nonpositive(self):
        ci = {"n": 40, "df": 39, "mean": 0.02, "ci_low": 0.01, "ci_high": 0.03, "unit": "x"}
        g = followup_gate([0.02, 0.02, 0.02, 0.0], [0.02] * 40, True, True, ci)
        self.assertTrue(g["stop_no_training"])

    def test_proceed_only_if_all_conditions(self):
        ci = {"n": 40, "df": 39, "mean": 0.02, "ci_low": 0.01, "ci_high": 0.03, "unit": "x"}
        g = followup_gate([0.02, 0.01, 0.03, 0.02], [0.02] * 40, True, True, ci)
        self.assertTrue(g["proceed_to_single_factor_optimization"])
        self.assertFalse(g["stop_no_training"])

    def test_correspondence_majority(self):
        eps = [{"snapshot_diff_nonzero": True}] * 3 + [{"snapshot_diff_nonzero": False}]
        c = correspondence_majority(eps, ["edge_remaining_computation_cycles_sum"])
        self.assertTrue(c["majority"])
        self.assertEqual(c["claim_level"].split(",")[0].strip(), "state-mediation description")


class TestSeedRange(unittest.TestCase):
    def test_new_range_unused_and_not_sealed(self):
        for s in range(SEED_START, SEED_END + 1):
            self.assertFalse(seed_occupied(s), s)
        self.assertTrue(seed_occupied(26001))
        self.assertTrue(seed_occupied(25001))
        self.assertTrue(seed_occupied(21001))
        self.assertTrue(seed_occupied(23001))
        self.assertTrue(seed_occupied(26931))
        self.assertFalse(stream_collision(27001, 26931))
        self.assertFalse(stream_collision(27040, 26200))
        self.assertTrue(stream_collision(1000, 1000))  # same stream
        self.assertTrue(stream_collision(1, 1 + 100000))  # 800000-700000 etc? 100000 is 800000-700000
        self.assertTrue(stream_collision(1, 1 + 900000))


class TestHookOrderDummy(unittest.TestCase):
    def test_dummy_world_same_slot(self):
        import t181u_hooks as hooks
        hooks._MODE = "intervene"
        import os
        os.environ["HDAS_T181U_MODE"] = "intervene"

        class Action:
            def __init__(self):
                self.local = 0
                self.offload = [1.0, 0, 0, 0, 0, 0]

        class Agent:
            def __init__(self, i):
                self.id = i
                self.action = Action()
                self.avail_action = [1] * 7
                self.task = SimpleNamespace(_state=0, owner=SimpleNamespace(kind="background"))
                self._offload_to_cloud = False
                self._cloud_idx = 0
                self.cur_server_id = 1

        class World:
            def __init__(self, arrived):
                self.time = 1
                self.num_servers = 5
                self.agents = [Agent(0)]
                self._t181_first_dag_arrived = arrived
                self._t181_action_log = []
                self._t181_n_changed_placements = 0
                self._t181_n_slots_changed = 0
                self._t181_submit_log = []
                self._t181_first_dag_arrival_slot = 1 if arrived else None
                self._t181_first_dag_ids = ["wf-0"] if arrived else []
                self._t181_arrival_snapshot = None
                self._current_agent_subtasks = {}
                self.execution = SimpleNamespace(is_inflight=lambda a: False)
                self._generate_dag_workflows = lambda: None
                self._generate_dag_workflows._t181_wrapped = True

            def _selected_action_index(self, agent):
                return 1

            def _set_agent_action_index(self, agent, idx):
                agent.action.local = 1 if idx == 0 else 0
                agent.action.offload = [0] * 6
                if idx > 0:
                    agent.action.offload[idx - 1] = 1

            def _is_action_available(self, agent, idx):
                return True

        # Monkeypatch EFT to a different index only to detect application.
        hooks._eft_index = lambda world, agent: 2
        w = World(arrived=True)
        hooks.maybe_rewrite(w)
        self.assertEqual(w._t181_n_changed_placements, 0)
        self.assertEqual(w._selected_action_index(w.agents[0]), 1)

        w2 = World(arrived=False)
        hooks.maybe_rewrite(w2)
        self.assertEqual(w2._t181_n_changed_placements, 1)
        self.assertEqual(int(w2.agents[0].action.offload[1]), 1)  # index 2 applied
        self.assertEqual(w2._t181_n_slots_changed, 1)

        # null does not change
        os.environ["HDAS_T181U_MODE"] = "null"
        hooks._MODE = "null"
        w3 = World(arrived=False)
        hooks.maybe_rewrite(w3)
        self.assertEqual(w3._t181_n_changed_placements, 0)
        self.assertEqual(int(w3.agents[0].action.offload[0]), 1)


if __name__ == "__main__":
    unittest.main()
