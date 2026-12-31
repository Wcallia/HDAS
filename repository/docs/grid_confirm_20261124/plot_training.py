"""Render all four seeds; descriptive diagnostics, never checkpoint selection."""
from common import *
setup()
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.transforms import ScaledTranslation
sys.path.insert(0,'C:/Users/Administrator/.agents/skills/nature-figure/scripts')
from audit_panel_alignment import require_matplotlib_panel_alignment

dest=HERE/'training_review';rows=load(dest/'curves.json')
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],'font.size':8,'axes.spines.right':False,
    'axes.spines.top':False,'svg.fonttype':'none','pdf.fonttype':42,'legend.frameon':False})
fig,axes=plt.subplots(2,2,figsize=(7.086614,5.118110))
fig.subplots_adjust(left=.11,right=.97,bottom=.15,top=.87,wspace=.35,hspace=.47)
colors=['#0072B2','#D55E00','#009E73','#CC79A7'];styles=['-','--','-.',':']
for col,(method,title) in enumerate([('flat','Flat-MAPPO'),('madqn','Adapted MADQN')]):
    for seed,color,style in zip(SEEDS,colors,styles):
        r=[x for x in rows if x['method']==method and x['seed']==seed]
        x=[v['window_end']/1000 for v in r]
        axes[0,col].plot(x,[100*v['four_cell_WSR'] if v['four_cell_WSR'] is not None else float('nan') for v in r],
                         color=color,ls=style,lw=1.3,marker='o',ms=3,label=f'Seed {seed}')
        axes[1,col].plot(x,[v['loss'] for v in r],color=color,ls=style,lw=1.3,marker='o',ms=3)
    axes[0,col].set(title=title,ylabel='Training macro WSR (%)',ylim=(0,100))
    axes[1,col].set(ylabel='Critic loss' if method=='flat' else 'TD mean squared loss')
    for row in range(2):
        ax=axes[row,col];ax.set(xlabel='Environment slots (thousands)',xticks=[8,16,24,32],xlim=(3,33))
        label='abcd'[row*2+col]
        ax.text(0,1,label,transform=ax.transAxes+ScaledTranslation(-23/72,9/72,fig.dpi_scale_trans),fontweight='bold',va='bottom')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,1),ncol=4)
fig.text(.5,.025,'Each line: one seed. Fixed 4k windows; completed episodes only. No convergence claim.',ha='center',fontsize=8)
require_matplotlib_panel_alignment(fig,json_out=str(dest/'training.alignment.json'),overlay_svg=str(dest/'training.alignment.svg'),
    tolerance_pt=1.5,gutter_tolerance_pt=1.5,require_panel_labels=True,strict=True)
fig.savefig(dest/'training_curves.svg')
fig.savefig(dest/'training_curves.pdf')
fig.savefig(dest/'training_curves.png',dpi=300)
plt.close(fig)
