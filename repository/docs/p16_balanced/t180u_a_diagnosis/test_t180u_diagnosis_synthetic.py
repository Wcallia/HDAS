# -*- coding: utf-8 -*-
"""Small synthetic tests for t180u diagnosis helpers. No official data I/O."""
from __future__ import annotations

import unittest
from fractions import Fraction

import t180u_lib as L


class ClassifyTests(unittest.TestCase):
    def test_success_late_failed_unfinished_exclusive(self):
        s = L.classify_workflow({"completed": True, "success": True, "makespan": 1, "deadline_relative": 2, "status": "completed"})
        self.assertTrue(s["exclusive_ok"])
        self.assertEqual(s["class"], "success")
        late = L.classify_workflow({"completed": True, "success": False, "makespan": 3, "deadline_relative": 2, "status": "completed"})
        self.assertEqual(late["class"], "late")
        failed = L.classify_workflow({"completed": False, "success": False, "status": "failed"})
        self.assertEqual(failed["class"], "failed")
        unf = L.classify_workflow({"completed": False, "success": False, "status": "unfinished"})
        self.assertEqual(unf["class"], "unfinished")
        # default missing status, not completed -> unfinished
        unf2 = L.classify_workflow({"completed": False, "success": False})
        self.assertEqual(unf2["class"], "unfinished")

    def test_success_flag_must_match_makespan_deadline(self):
        with self.assertRaises(RuntimeError):
            L.classify_workflow({"completed": True, "success": True, "makespan": 5, "deadline_relative": 2})


class IdentityTests(unittest.TestCase):
    def setUp(self):
        self.base = {
            "workflow_id": "wf-0",
            "create_time": 2.75,
            "deadline_relative": 6.4,
            "edges": [["t0", "t1"]],
            "preferred_agent_id": 5,
            "tasks": {
                "t0": {"compute_workload": 10, "input_size": 1, "output_size": 2, "predecessors": []},
                "t1": {"compute_workload": 20, "input_size": 3, "output_size": 4, "predecessors": ["t0"], "status": "finished", "placement": 4},
            },
        }

    def test_hash_ignores_workflow_id_and_placement(self):
        a = dict(self.base)
        b = dict(self.base)
        b["workflow_id"] = "wf-99"
        b["tasks"] = {
            "t0": dict(self.base["tasks"]["t0"]),
            "t1": {**self.base["tasks"]["t1"], "placement": 99, "status": "failed", "start_time": 9, "finish_time": 10},
        }
        self.assertEqual(L.exo_identity_hash(a), L.exo_identity_hash(b))

    def test_hash_changes_with_compute_or_deadline(self):
        a = L.exo_identity_hash(self.base)
        other = dict(self.base)
        other["deadline_relative"] = 7.0
        self.assertNotEqual(a, L.exo_identity_hash(other))
        other2 = dict(self.base)
        tasks = {"t0": dict(self.base["tasks"]["t0"]), "t1": dict(self.base["tasks"]["t1"])}
        tasks["t0"]["compute_workload"] = 11
        other2["tasks"] = tasks
        self.assertNotEqual(a, L.exo_identity_hash(other2))

    def test_predecessor_and_edge_order_do_not_change_hash(self):
        a = {
            "workflow_id": "wf-1",
            "create_time": 1.5,
            "deadline": 4.8,
            "edges": [["t7", "t3"], ["t10", "t3"]],
            "preferred_agent_id": 0,
            "tasks": {
                "t3": {"compute_workload": 1, "input_size": 1, "output_size": 1, "predecessors": ["t10", "t7"]},
                "t7": {"compute_workload": 2, "input_size": 1, "output_size": 1, "predecessors": []},
                "t10": {"compute_workload": 3, "input_size": 1, "output_size": 1, "predecessors": []},
            },
        }
        b = {
            "workflow_id": "wf-1",
            "create_time": 1.5,
            "deadline_relative": 4.8,
            "edges": [["t10", "t3"], ["t7", "t3"]],
            "preferred_agent_id": 0,
            "tasks": {
                "t10": {"compute_workload": 3, "input_size": 1, "output_size": 1, "predecessors": []},
                "t7": {"compute_workload": 2, "input_size": 1, "output_size": 1, "predecessors": []},
                "t3": {"compute_workload": 1, "input_size": 1, "output_size": 1, "predecessors": ["t7", "t10"], "placement": 2},
            },
        }
        self.assertEqual(L.exo_identity_hash(a), L.exo_identity_hash(b))

    def test_trace_deadline_key_matches_eval_deadline_relative(self):
        eval_rec = self.base
        trace_rec = {
            "workflow_id": "wf-0",
            "create_time": 2.75,
            "deadline": 6.4,
            "edges": [["t0", "t1"]],
            "preferred_agent_id": 5,
            "tasks": {
                "t0": {"compute_workload": 10, "input_size": 1, "output_size": 2, "predecessors": [], "task_type": 1},
                "t1": {"compute_workload": 20, "input_size": 3, "output_size": 4, "predecessors": ["t0"], "task_type": 0},
            },
        }
        self.assertEqual(L.exo_identity_hash(eval_rec), L.exo_identity_hash(trace_rec))


class MacroPooledTests(unittest.TestCase):
    def test_macro_not_replaced_by_pooled_or_net_success(self):
        # episode 1: 1/1, episode 2: 1/10. Equal-weight macro = (1 + 0.1)/2 = 0.55
        # pooled = 2/11. Net success count is uninformative without denominator.
        episodes = [(1, 1), (1, 10)]
        macros = [L.as_fraction(s, a) for s, a in episodes]
        macro = L.equal_mean(macros)
        pooled = L.pooled_wsr(episodes)
        self.assertEqual(macro, Fraction(11, 20))
        self.assertEqual(pooled, Fraction(2, 11))
        self.assertNotEqual(macro, pooled)

    def test_official_block_mean_equals_equal_scene_mean_of_Abar_minus_eft(self):
        # two seeds, two scenes, two A models; tiny fixture
        # seed0 scene0 A: 1, 0 ; EFT 1 -> Abar=1/2, d_s= -1/2
        # This just checks the equal-mean nesting.
        A = {
            ("s1", "C0", 0): Fraction(1, 1),
            ("s2", "C0", 0): Fraction(0, 1),
            ("s1", "slack3", 0): Fraction(1, 2),
            ("s2", "slack3", 0): Fraction(1, 2),
        }
        E = {("C0", 0): Fraction(1, 1), ("slack3", 0): Fraction(0, 1)}
        d0 = L.equal_mean([
            L.equal_mean([A[("s1", "C0", 0)], A[("s2", "C0", 0)]]) - E[("C0", 0)],
            L.equal_mean([A[("s1", "slack3", 0)], A[("s2", "slack3", 0)]]) - E[("slack3", 0)],
        ])
        self.assertEqual(d0, L.equal_mean([Fraction(-1, 2), Fraction(1, 2)]))
        self.assertEqual(d0, Fraction(0, 1))


class FourcellTests(unittest.TestCase):
    def test_four_cells_and_noncommon(self):
        self.assertEqual(L.fourcell(True, False), "Aonly")
        self.assertEqual(L.fourcell(False, True), "EFTonly")
        self.assertEqual(L.fourcell(True, True), "both")
        self.assertEqual(L.fourcell(False, False), "neither")
        c = L.empty_fourcell()
        L.add_fourcell(c, "EFTonly")
        L.add_fourcell(c, "EFTonly")
        L.add_fourcell(c, "both")
        self.assertEqual(c, {"Aonly": 0, "EFTonly": 2, "both": 1, "neither": 0})
        # net workflow wins must not be treated as official macro d
        net = c["Aonly"] - c["EFTonly"]
        self.assertEqual(net, -2)


class ForkTests(unittest.TestCase):
    def test_first_action_fork_does_not_skip_unbound(self):
        actions_a = [{"slot": 1, "actions": [4, 5, 3]}, {"slot": 2, "actions": [1, 1, 1]}]
        actions_e = [{"slot": 1, "actions": [4, 5, 5]}, {"slot": 2, "actions": [0, 0, 0]}]
        fork = L.first_action_vector_fork(actions_a, actions_e)
        self.assertEqual(fork["first_action_fork_slot"], 1)
        self.assertEqual(fork["differing_agents"], [2])
        # no decisions at slot 1 -> unbound
        decisions_a = [{"slot": 55, "agent_id": 0, "workflow_id": "wf-0", "subtask_id": "t0", "proposed": 4, "post_repair": 4, "exec_device": "edge"}]
        decisions_e = [{"slot": 55, "agent_id": 0, "workflow_id": "wf-0", "subtask_id": "t0", "proposed": 5, "post_repair": 5, "exec_device": "cloud"}]
        assignments_a = [{"slot": 55, "workflow_id": "wf-0", "subtask_id": "t0", "assigned_agent_id": 0, "preferred_agent_id": 5}]
        assignments_e = list(assignments_a)
        ann = L.annotate_fork_binding(fork, decisions_a, decisions_e, assignments_a, assignments_e, first_arrival_slot=55)
        self.assertTrue(ann["fork_before_first_arrival"])
        self.assertEqual(ann["n_differing_unbound"], 1)
        self.assertEqual(ann["n_differing_bound"], 0)
        self.assertTrue(ann["decision_fork_after_action_fork"])
        self.assertFalse(ann["resource_state_observed"])

    def test_identical_actions(self):
        acts = [{"slot": 1, "actions": [1, 2]}, {"slot": 2, "actions": [3, 4]}]
        fork = L.first_action_vector_fork(acts, acts)
        self.assertTrue(fork["identical_on_common_slots"])
        self.assertIsNone(fork["first_action_fork_slot"])


if __name__ == "__main__":
    unittest.main()
