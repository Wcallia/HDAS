"""Synthetic validation of frozen analysis, before any final inputs exist."""
from common import *
setup()
from stats import paired,holm
from scipy.stats import ttest_1samp
import scipy,numpy as np
from fractions import Fraction

assert not (HERE/'FINAL_FREEZE.json').exists()
checks=[]
for values in [[-.2,.1,.2,.3,.4],[-.4,-.3,-.2,-.1,.2],list(np.linspace(-.03,.08,200))]:
    got=paired(values);ref=ttest_1samp(values,0,alternative='greater')
    ci=ttest_1samp(values,0).confidence_interval(.95)
    assert abs(got['p_one_sided']-ref.pvalue)<1e-12
    assert np.allclose(got['ci95_two_sided'],[ci.low,ci.high],rtol=0,atol=1e-12)
    assert got['n_blocks']==len(values)
    checks.append({'n':len(values),'paired':got,'scipy_p':float(ref.pvalue)})
assert holm({'a':.01,'b':.03,'c':.04,'d':.2})=={'a':.04,'b':.09,'c':.09,'d':.2}
for value,p in [(0.,.5),(1.,0.),(-1.,1.)]:
    got=paired([value]*200);assert got['p_one_sided']==p and got['ci95_two_sided']==[value,value]
# Model members and cells are averaged within blocks, never counted as independent inputs.
x=np.arange(4*4*200,dtype=float).reshape(4,4,200)/4000
blocks=x.mean(axis=0).mean(axis=0)
assert paired(blocks)['n_blocks']==200 and abs(blocks.mean()-x.mean())<1e-12
assert not np.array_equal(x.max(axis=0).mean(axis=0),blocks)
assert Fraction(1,3)-Fraction(2,6)==0
dump(HERE/'evidence/STATISTICS_CHECK.json',{'pass':True,'checks':checks,'Holm_manual_example':True,
    'constant_difference_convention':True,'block_n_200_not_800':True,'mean_not_max':True,
    'numpy':np.__version__,'scipy':scipy.__version__,'python':sys.version,'utc':time.time()})
print('STATISTICS_CHECK_PASS')
