# P15 frozen P14 checkpoints (read-only)

The environment, protocol, and network are unchanged from P14, so P15 reuses the already-trained P14 baseline controls and uses the P14 8k policy checkpoints only as **calibration roll-in weights**. None of these files may be overwritten, deleted, or resumed from as P15 training starts. P15 seeds 1-4 train from the original initialization in a new directory.

SHA-256 values below are copied from the official `complete.json` (actors) or computed on the final `madqn.pt`. They are recorded here before P15 calibration.

## P14 policy 8k checkpoints (calibration inputs only)

Path pattern: `data/revision_runs_20261024/p14_eft_kl_20261112/runs_p14/seed{i}/models/checkpoint_slots_8000/`

| Seed | complete.json steps | actor_agent0.pt sha256 | training_state.pt sha256 | manifest git |
|------|---------------------|------------------------|--------------------------|--------------|
| 1 | 8000 | 2164e510c9a99696c5c568a46ab5363840a8baadd31049af52a9edb737c902ca | 7613705d71c2aa506ff8003705d4f0e08328afca4cc0158af32eb22bb5edfc67 | a14245f (training finished before the 9a64fbc eval-script commit; training code was already frozen) |
| 2 | 8000 | 849017de0c6a3bac277c468740c1de4d7b03f0d23ac9fb0d56c0655c4e63c00a | fac0775021f9f01edb33fc6724de8dea780ad984647afb9357f2ee9b9dd77b14 | 9a64fbc (docs-only eval scripts; no training-code change) |
| 3 | 8000 | 056b768dbc599b34c9da482a6c9d5ae0ec0327ff981e175aafdba6758e7b64b4 | 766612411c63db1a37f914545b07e8ffca577b4acf8be48469882e2a93094682 | 9a64fbc |
| 4 | 8000 | 173a410bf6266a10f54044f6703d9634aa6f33fd4c5161b9dca21cb09b1c42ac | 9e9a0e49bbed0ed287e0d5771c68f88d234eff8ed2f8e519a61804c2ee74117e | 9a64fbc |

P15 training must not load these weights. Official `vnrom_*.pt` in these snapshots are empty OrderedDicts (already documented in the P14 diagnostic).

## Frozen Flat-MAPPO controls (no retrain)

Path: `data/revision_runs_20261024/p14_eft_kl_20261112/baselines/flat_s{i}/` final 24k weights. Control statistic on 22001-22020: max WSR_w over seeds 1-3.

| Seed | steps | actor_agent0.pt sha256 (complete.json) |
|------|-------|----------------------------------------|
| 1 | 24000 | 8bfc8727887433afd35a7753c0fd5a6c290ca986473ecca7797748f5c393d696 |
| 2 | 24000 | 66166e86ab9dc305d6fba9c8e4d7d07971d8bbfc3eb27ce1aa5031300b687418 |
| 3 | 24000 | 278958d4e500794b9938c8eef25a091f8147d558b6a351fd4fa230d1638f2049 |

## Frozen Adapted MADQN controls (no retrain)

Final weights only: `data/revision_runs_20261024/p14_eft_kl_20261112/baselines/madqn_s{i}/checkpoints/slots_24000/models/madqn.pt`. Intermediate slot snapshots exist and must be left untouched; eval must use the 24k file. Control statistic on 22001-22020: max WSR_w over seeds 1-3.

| Seed | env_slots | sha256 of slots_24000/models/madqn.pt |
|------|-----------|----------------------------------------|
| 1 | 24000 | cef20427083d26f4285986fdd2779be286ab056fe7312e1e46fc1c80c82b1d2b |
| 2 | 24000 | a052a7984c6e1d866ce65fff85117eaf0180ebccadf4d173ef397dc98bdc5635 |
| 3 | 24000 | 5b325b6dd0f53bb24c566db7f86668c691f3d8aa0cedfe14273c2453e605ffa5 |

## Deterministic baselines

EFT placement rule (`--baseline heft`) and Cloud-Greedy (`--baseline cloud_greedy`, not `cloud_greedy_legacy`) are evaluated on the same frozen 22001-22020 traces. They have no learned checkpoint.

## Compatibility

Env, protocol, λ, and observation/action spaces are unchanged from the P14 retrain, so these baselines remain compatible and are not retrained in P15.
