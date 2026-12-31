"""Resolve preserved technical attempts; unchanged frozen recomputation/statistics."""
from common import *
from runtime_io import FINAL_RUNTIME
import evaluation
assert load(FINAL_RUNTIME/'result.json')['complete']
resolver=load(HERE/'JOB_RESOLUTION.json');original_jobs=evaluation.jobs
def resolved(probe=False):
    assert not probe
    rows=original_jobs(False)
    for j in rows:j['output']=Path(resolver[j['name']])
    return rows
evaluation.jobs=resolved
import analyze
analyze.analyze(False)
