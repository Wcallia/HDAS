"""Inventory the legacy discrete Actor's parameter names without a Gym runtime."""

import argparse
from pathlib import Path

import torch

from onpolicy.algorithms.r_mappo.algorithm.r_actor_critic import R_Actor
from onpolicy.config import get_config

from .archive import write_json


class Discrete:
    n = 6


def inventory():
    modes = {
        "legacy": {},
        "learned_modulation": {"modulation_mode": "learned"},
        "learned_eft": {"eft_prior": "learned"},
        "p11": {"heft_residual": True},
        "p12": {"eft_fixed_prior": True},
        "p14": {"eft_fixed_prior": True, "eft_kl_beta": 0.01},
        "soft_dag": {"dag_mask_mode": "soft", "use_dag_mask": True},
    }
    configurations = {}
    for label, settings in modes.items():
        args = get_config().parse_args([])
        args.use_dag = True
        args.use_gnn_fusion = True
        args.use_recurrent_policy = True
        for key, value in settings.items():
            setattr(args, key, value)
        actor = R_Actor(args, [16], Discrete())
        configurations[label] = {
            "parameter_count": sum(parameter.numel() for parameter in actor.parameters()),
            "parameters": {name: list(parameter.shape) for name, parameter in actor.named_parameters()},
        }
    p12 = configurations["p12"]["parameters"]
    residual = ("act.action_out.linear.", "p12_meta_head.", "heft_residual_head.")
    assert all(any(name.startswith(prefix) for name in p12) for prefix in residual)
    return {
        "actor": "onpolicy/algorithms/r_mappo/algorithm/r_actor_critic.py:R_Actor",
        "profiles": configurations,
        "p12_residual_parameter_names": [name for name in p12 if name.startswith(residual)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    write_json(args.output, inventory())


if __name__ == "__main__":
    main()
