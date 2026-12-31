"""P16 subprocess entry points. Every invocation belongs to the bounded driver."""
from pathlib import Path
import os
import runpy
import sys

DOC = Path(__file__).resolve().parent
ROOT = DOC.parents[1]
sys.path[:0] = [str(ROOT/"tools"),str(ROOT.parents[1]/".venv_hdas/Lib/site-packages"),str(ROOT)]
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["P1_SKIP_ROLLOUT_DUMP"] = "1"
for name in ("HDAS_DIAG","HDAS_P10_DECISION_DIAG","HDAS_LOCAL_MASK","HDAS_DIAG_PERTURB",
             "HDAS_FIRST_INFEAS","CUDA_VISIBLE_DEVICES","HDAS_TRAIN_MIX_LOG","HDAS_TRAIN_DIAG"):
    os.environ.pop(name,None)


def run_script(path, argv):
    sys.argv = [str(path)]+argv
    runpy.run_path(str(path), run_name="__main__")


def main():
    import torch
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    mode, args = sys.argv[1],sys.argv[2:]
    if mode == "accept":
        from accept import main
        main()
    elif mode == "train":
        from train import main
        main(args[0],int(args[1]))
    elif mode == "traces":
        from common import SETTINGS,OUT
        for sc,(slack,tasks,ratio) in SETTINGS.items():
            run_script(ROOT/"tools/generate_workflow_traces.py",
                ["--preset","settingC","--seed_start","24001","--seed_end","24020",
                 "--deadline_slack",str(slack),"--dag_num_tasks",str(tasks),
                 "--dag_ratio",str(ratio),"--out_root",str(OUT/"traces"/sc)])
        from evaluate import freeze_traces
        freeze_traces()
    elif mode == "eval":
        from evaluate import main
        main(args[0],int(args[1]),args[2])
    elif mode == "aggregate":
        from aggregate import main
        main()
    else:
        raise ValueError(mode)


if __name__=="__main__":
    main()
