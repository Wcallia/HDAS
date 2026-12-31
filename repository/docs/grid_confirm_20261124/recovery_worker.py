"""Same frozen evaluator; bounded-memory file hashing only."""
from common import *
import eval_worker as original
import argparse
original.rev.sha=sha

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kind',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--trace',type=Path,required=True);p.add_argument('--seed-start',type=int,required=True);p.add_argument('--episodes',type=int,required=True)
    a=p.parse_args();original.run(a.kind,a.output,a.trace,a.seed_start,a.episodes)
