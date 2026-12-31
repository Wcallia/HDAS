"""Fixed development gates, arithmetic and input integrity from all 64 jobs."""
from collections import defaultdict
import gzip
import json
import math
import statistics
from common import *


def mean(xs):
    vals=[float(x) for x in xs if x is not None]
    return statistics.mean(vals) if vals else None


def main():
    all_arms={}
    episodes=[]
    checks=[]
    for arm,seed,sc in jobs():
        name=job_name(arm,seed,sc)
        folder=EVIDENCE/"eval"/name
        summ=load(folder/"summary.json")
        eps=summ["episodes"]
        require(len(eps)==20 and sorted(e["test_seed"] for e in eps)==list(range(24001,24021)),"incomplete "+name)
        workflows=defaultdict(list)
        with gzip.open(folder/"workflows.jsonl.gz","rt",encoding="utf-8") as f:
            for line in f:
                row=json.loads(line)
                workflows[int(row["test_seed"])].append(row)
        for ep in eps:
            ws=workflows[int(ep["test_seed"])]
            success=sum(bool(r["success"]) for r in ws)
            require(ep["admitted"]==len(ws) and ep["success"]==success,"workflow denominator "+name)
            expected=success/len(ws)
            require(abs(expected-ep["WSR"]/100)<=1e-12,"WSR arithmetic "+name)
            require(all(math.isfinite(float(ep[k])) for k in ("WSR","admitted","success")),"nonfinite "+name)
            episodes.append(dict(arm=arm,seed=seed,scenario=sc,**ep))
        all_arms[name]=dict(arm=arm,seed=seed,scenario=sc,wsr=mean(e["WSR"]/100 for e in eps),
                           AMS=mean(e.get("AMS") for e in eps),CDC=mean(e.get("CDC") for e in eps),
                           AMS_valid_episodes=sum(e.get("AMS") is not None for e in eps),
                           CDC_valid_episodes=sum(e.get("CDC") is not None for e in eps),
                           totals={k:sum(e.get(k,0) for e in eps) for k in
                                   ("admitted","success","late","failed","unfinished","completed")},
                           official_summary={k:summ.get(k) for k in ("WSR","AMS","CDC")},
                           workflow=load(folder/"workflow_digest.json"),
                           exo={str(e["test_seed"]):e.get("exo_trail_sha256") for e in eps})
    pairing=[]
    for sc in SCENARIOS:
        arms={n:r for n,r in all_arms.items() if r["scenario"]==sc}
        require(len(arms)==16,"arm count")
        for ts in range(24001,24021):
            for field in ("workflow","exo"):
                vals={r[field].get(str(ts)) for r in arms.values()}
                pairing.append(dict(scenario=sc,test_seed=ts,field=field,pass_gate=None not in vals and len(vals)==1))
    input_pass=all(r["pass_gate"] for r in pairing)
    dump(EVIDENCE/"input_consistency.json",dict(pass_gate=input_pass,checks=pairing))
    weighted={}
    for arm,seed,_ in jobs():
        prefix=f"{arm}_s{seed}" if seed else arm
        weighted[prefix]=mean(all_arms[job_name(arm,seed,sc)]["wsr"] for sc in SCENARIOS)
    controls=dict(heft=weighted["heft"],cloud_greedy=weighted["cloud_greedy"],
                  flat=max(weighted[f"flat_s{s}"] for s in (1,2,3)),
                  madqn=max(weighted[f"madqn_s{s}"] for s in (1,2,3)))
    diff={s:weighted[f"B_s{s}"]-weighted[f"A_s{s}"] for s in SEEDS}
    protect={sc:mean(all_arms[job_name("B",s,sc)]["wsr"] for s in SEEDS)-all_arms["heft_"+sc]["wsr"]
             for sc in SCENARIOS}
    beat={s:all(weighted[f"B_s{s}"]>v for v in controls.values()) for s in SEEDS}
    gates=dict(B_minus_A=mean(diff.values())>0 and sum(v>0 for v in diff.values())>=3,
               every_B_beats_all=all(beat.values()),scenario_protection=all(v>=-.02 for v in protect.values()),
               input_consistency=input_pass,complete=True)
    result=dict(verdict="PASS" if all(gates.values()) else "FAIL",gates=gates,
                B_minus_A=diff,B_minus_A_mean=mean(diff.values()),B_beats_all=beat,controls=controls,
                protection=protect,weighted_wsr=weighted,per_scenario=all_arms,
                WSR_arithmetic_pass=True,episode_rows=len(episodes))
    dump(EVIDENCE/"per_episode.json",episodes)
    dump(EVIDENCE/"result.json",result)
    # Metrics and comparison are frozen; a pass identifies the entire four-seed
    # checkpoint set, never a selected seed or intermediate checkpoint.
    if result["verdict"]=="PASS":
        dump(EVIDENCE/"FROZEN_CANDIDATE.json",dict(arm="B",step=8000,seeds=SEEDS,
             checkpoints={s:load(EVIDENCE/"train"/f"B_s{s}"/"complete.json") for s in SEEDS}))
    print("P16",result["verdict"],gates,flush=True)


if __name__=="__main__":
    main()
