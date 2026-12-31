"""Frozen P16 identities, paths, limits and shared serialization."""
import hashlib
import json
from pathlib import Path

DOC = Path(__file__).resolve().parent
ROOT = DOC.parents[1]
DATA = ROOT.parents[1]/"data/revision_runs_20261024"
OUT = DATA/"p16_balanced_20261117"
EVIDENCE = DOC/"actual"
BASE_SHA = "27e6ddfbbe044410a51bcbce3f9c65177232635a"
SEEDS = (1,2,3,4)
SCENARIOS = ("C0","slack3","ratio20","stress")
SETTINGS = {"C0":(10,8,10), "slack3":(3,8,10), "ratio20":(10,8,20), "stress":(3,12,20)}
DEV_START, DEV_END = 24001,24020
TRAIN_CAP, SEED_CAP, ACCEPT_CAP = 8400,1000,240
EVAL_CAP, EVAL_JOB_CAP, EVAL_WORKERS = 14400,1800,4
TRACE_CAP = 120
PROTO = "--c0_r1_protocol --c0_r1_arrival_horizon 200 --gamma 1.0 --cloud_max_concurrency 2"


def dump(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def trace_dir(sc):
    return OUT/"traces"/sc/"settingC_24001-24020"


def source(arm,seed):
    if arm in ("A","B"):
        return OUT/"train"/f"{arm}_s{seed}"
    return DATA/"p14_eft_kl_20261112/baselines"/f"{arm}_s{seed}"


def model_dir(arm,seed):
    p = source(arm,seed)
    if arm in ("A","B"):
        return p/"models/checkpoint_slots_8000"
    if arm == "madqn":
        return p/"checkpoints/slots_24000/models"
    return p/"models"


def jobs():
    controls = [("heft",0),("cloud_greedy",0)]
    learned = [(arm,s) for arm in ("A","B") for s in SEEDS]
    learned += [(arm,s) for arm in ("flat","madqn") for s in (1,2,3)]
    return [(arm,s,sc) for arm,s in controls+learned for sc in SCENARIOS]


def job_name(arm,seed,sc):
    return f"{arm}_s{seed}_{sc}" if seed else f"{arm}_{sc}"
