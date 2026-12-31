"""Frozen fixed-model/input-block paired statistics. No checkpoint selection."""
import numpy as np
from scipy.stats import t as student_t

def paired(values):
    x=np.asarray(values,dtype=float)
    assert x.ndim==1 and len(x)>=2 and np.isfinite(x).all()
    n=len(x);mean=float(x.mean());sd=float(x.std(ddof=1));se=sd/np.sqrt(n)
    if sd==0:
        statistic=None;p=0. if mean>0 else (1. if mean<0 else .5)
        interval=[mean,mean]
    else:
        statistic=mean/se;p=float(student_t.sf(statistic,n-1))
        margin=float(student_t.ppf(.975,n-1)*se);interval=[mean-margin,mean+margin]
    return {'n_blocks':n,'mean_difference':mean,'sd':sd,'t':statistic,'df':n-1,
            'ci95_two_sided':interval,'p_one_sided':p,'wins':int((x>0).sum()),'ties':int((x==0).sum()),'losses':int((x<0).sum()),
            'mean_strictly_positive':bool(mean>0)}

def holm(pvalues):
    keys=sorted(pvalues,key=pvalues.get);adjusted={};running=0.
    for i,k in enumerate(keys):
        running=max(running,(len(keys)-i)*pvalues[k]);adjusted[k]=min(1.,running)
    return adjusted
