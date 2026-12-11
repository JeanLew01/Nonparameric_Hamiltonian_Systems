"""Cross-target figure in the layout and style of the paper's Figure 6 (../paper_figures.py, double_policy):
mean positive graph residual (top) and success rate (bottom) of the four policies, 500 paired initial states,
pointwise 95% bands.  One column per library -> target pair.

    python figure.py <name> <source:target> [<source:target> ...]      # writes figures/<name>.pdf and .png
"""
from pathlib import Path
import sys,os
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent))
_argv=sys.argv;sys.argv=['paper_figures.py','9',str(HERE/'figures')]
import paper_figures as P
sys.argv=_argv
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
N=500;TITLE={'up':'Up–up target','down':'Down–down target','mid2':r'Target $q=(0,\pi)$','mid4':r'Target $q=(\pi,0)$'}
INPUTS={'up':'snippets of the up–up library','down':'snippets of the down–down library','pool':'snippets of both libraries'}

def curves(study,name):
    cache=HERE/'figures'/f'curves_{study}.npz'
    if cache.exists():return dict(np.load(cache))
    out={}
    for arm in ['D','D+E','D+T8','D+E+T8']:
        S=Q=None;hits=[]
        for i in range(N):
            with np.load(HERE/'results'/study/'main'/name/arm/f'{i}.npz') as d:
                s=np.maximum(d['score'].astype(np.float64),0);S=s if S is None else S+s;Q=s*s if Q is None else Q+s*s;m=d['metrics']
                if m[0]>0:hits.append(m[1])
        mean=S/N;out[f'{arm}/mean']=mean;out[f'{arm}/sd']=np.sqrt(np.maximum(Q/N-mean*mean,0)*N/(N-1));out[f'{arm}/hits']=np.sort(hits)
    np.savez_compressed(cache,**out);return out

def main():
    name=sys.argv[1];pairs=[tuple(p.split(':')) for p in sys.argv[2:]];(HERE/'figures').mkdir(exist_ok=True)
    k=P.start(10.8,10);z=1.959963984540054;n=N
    fig,axs=plt.subplots(2,len(pairs),figsize=(10.8*len(pairs)/2,6.5),sharex='col',layout='constrained',squeeze=False)
    for col,(source,target) in enumerate(pairs):
        C=curves(f'{source}_to_{target}',target)
        for j,(arm,label) in enumerate(zip(['D','D+E','D+T8','D+E+T8'],['D','D+E','D+T','D+E+T'])):
            mean=C[f'{arm}/mean'];sd=C[f'{arm}/sd'];hits=C[f'{arm}/hits'];t=np.arange(len(mean))*.1;p=np.searchsorted(hits,t,side='right')/n
            lo,hi=mean-z*sd/np.sqrt(n),mean+z*sd/np.sqrt(n);c=(p+z*z/(2*n))/(1+z*z/n);h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n);plo,phi=c-h,c+h
            g=np.unique(np.r_[np.arange(101),np.round(np.logspace(2,np.log10(len(t)-1),1500)).astype(int)])
            axs[0,col].fill_between(t[g],np.maximum(lo,0)[g],hi[g],color=P.POLICY[j],alpha=.18,lw=0);axs[1,col].fill_between(t[g],100*np.clip(plo,0,1)[g],100*np.clip(phi,0,1)[g],step='post',color=P.POLICY[j],alpha=.18,lw=0)
            axs[0,col].plot(t,mean,color=P.POLICY[j],lw=1.7);axs[1,col].step(t,100*p,where='post',color=P.POLICY[j],lw=1.7,label=f'{label} ({len(hits)}/{n})')
        axs[0,col].set_title(f'{TITLE[target]}, {INPUTS[source]}');axs[0,col].set_ylim(0,None);axs[1,col].set_ylim(-2,102)
        axs[1,col].yaxis.set_major_formatter(PercentFormatter(100));axs[1,col].set_xlabel('Time (s)');axs[1,col].legend(loc='upper left',fontsize=8*k,frameon=False)
        for row in range(2):
            ax=axs[row,col];ax.set_xscale('symlog',linthresh=10);ax.set_xlim(0,10000);ax.set_xticks([0,10,100,1000,10000],['0','10','100','1000','10,000']);ax.grid(alpha=.2)
            for tick in ax.get_xticklabels():
                if tick.get_text()=='1000':tick.set_horizontalalignment('right')
                if tick.get_text()=='10,000':tick.set_horizontalalignment('left')
    axs[0,0].set_ylabel(r'$\overline{V}_+$ (J)');axs[1,0].set_ylabel(r'$\widehat{p}$')
    fig.savefig(HERE/'figures'/f'{name}.pdf',bbox_inches='tight',pad_inches=.03);fig.savefig(HERE/'figures'/f'{name}.png',dpi=200,bbox_inches='tight',pad_inches=.03);print('written',HERE/'figures'/f'{name}.pdf')

if __name__=='__main__':main()
