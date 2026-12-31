"""Read existing ledger identities, training times and baseline artifacts before preregistration."""
from collections import defaultdict
import subprocess
from common import *

status = subprocess.check_output(["git","status","--porcelain"],cwd=ROOT,text=True)
train_log = DATA/"p15_eft_kl_20261113/logs/train8k/driver_status.json"
eval_log = DATA/"p15_eft_kl_20261113/logs/eval8k/driver_status.json"
training = load(train_log)["seeds"]
evals = load(eval_log)["jobs"]
times = defaultdict(list)
for job in evals:
    name = job["job"]
    family = next(x for x in ("heft","cloud_greedy","p15","flat","madqn") if name.startswith(x+"_"))
    times[family].append(job["dt_seconds"])
files = list((DATA/"frozen_traces").iterdir())
require(not any("24001" in p.name or "24020" in p.name for p in files), "development trace name occupied")
ledgers = list((ROOT/"docs").rglob("*LEDGER*.md"))
ledgers += list(DATA.glob("*/REPLAY_LEDGER.md")) + list(DATA.glob("*/docs/REPLAY_LEDGER.md"))
ledger_matches = {str(p):[line for line in p.read_text(encoding="utf-8").splitlines()
                           if "24001" in line or "24020" in line] for p in ledgers}
require(not any(ledger_matches.values()), "development identity already registered")
baseline = {}
for arm in ("flat","madqn"):
    for seed in (1,2,3):
        p = source(arm,seed)
        complete = load(p/"complete.json")
        model = model_dir(arm,seed)
        require(model.is_dir(),str(model))
        checkpoints = {f.name:sha(f) for f in sorted(model.glob("*.pt"))}
        require(checkpoints, "no baseline models")
        baseline[f"{arm}_s{seed}"] = dict(path=str(p), models=str(model),
            manifest_sha=sha(p/"manifest.json") if (p/"manifest.json").exists() else None,
            complete=complete, sha256=checkpoints)
result = dict(baseline_sha=BASE_SHA, status_before=status,
    ledgers={str(p):sha(p) for p in ledgers}, unused_identity_check=ledger_matches,
    existing_trace_directory_names=[p.name for p in files if p.is_dir()],
    sources={str(p):sha(p) for p in (train_log,eval_log)},
    training_seconds=[x["wall_seconds"] for x in training],
    eval_seconds={k:dict(n=len(v),sum=sum(v),max=max(v)) for k,v in times.items()},
    projected_train_seconds=2*sum(x["wall_seconds"] for x in training),
    projected_serial_eval_seconds=sum(sum(v) for v in times.values())+sum(times["p15"]),
    baselines=baseline)
dump(DOC/"BASELINE.json",result)
print("Inventory written, new identity 24001-24020 free")
