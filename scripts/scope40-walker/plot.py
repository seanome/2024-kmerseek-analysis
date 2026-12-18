"""Render reviewed Walker scoring outputs and optional historical sampled curves."""
import argparse
import json
from walker import TOOLS, read, require, settings
from pathlib import Path
from collections import defaultdict
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter
styles={'foldseek':('Foldseek','black','-'),'foldseek_tm':('Foldseek-TM','black','--'),'3di_sensitive':('3Di sensitive','#999999','-'),'3di_exact':('3Di exact','#999999','--'),'tea_sensitive':('TEA sensitive','#c95c00','-'),'tea_exact':('TEA exact','#c95c00','--'),'mmseqs2':('MMseqs2','#55b2db','-')}
colors=['#d9a412','#249e80','#187bb0','#c487a3']


def draw(folder, reference=None):
    audit = json.loads((folder/'audit.json').read_text())
    require(audit['status']=='scored_pending_review', 'incomplete scoring')
    matplotlib.rcParams['svg.fonttype']='none'
    new = defaultdict(list)
    ends = set()
    for r in read(folder/'curves.tsv'):
        key = ('shuffle.' if r['arm']=='shuffled' else '') + r['name']
        new[key].append((int(r['fp']),int(r['tp'])))
        if r['end']=='True':
            ends.add(key)
    for key in settings()[0]:
        require(key in new and 'shuffle.'+key in new,key)
    require(set(TOOLS)<=set(new),'missing comparators')
    panels=[new]
    if reference is not None:
        ref = defaultdict(list)
        ref.update({k:new[k] for k in TOOLS})
        for r in read(reference):
            if r['search'].startswith('kmerseek.'):
                ref[r['search']].append((int(r['different_fold_hits']),int(r['true_pairs'])))
        require(len(ref)>7,'missing historical data')
        panels.append(ref)
    fig,axes=plt.subplots(1,len(panels),figsize=(16 if reference else 11,8),sharey=True,squeeze=False)
    fig.subplots_adjust(left=.095,right=.98,bottom=.16,top=.74,wspace=.08)
    for ax,data,title in zip(axes[0],panels,['Kmerseek 0.6.0','Kmerseek 0.5.0']):
        for name,points in data.items():
            if name in styles:
                _,color,ls=styles[name]; width=2.2
            else:
                n=int(re.search(r'(\d+)\.k\d+\.',name)[1])
                color=colors[int(n>3)+int(n>8)+int(n>19)]
                ls=':' if name.startswith('shuffle.') else '-';width=1.2
            x,y=zip(*points)
            ax.plot(x,y,ls,color=color,lw=width)
            if name in ends:ax.plot(x[-1],y[-1],'o',color=color,ms=4)
        ax.axvline(48314,color='#c6c6c6',lw=.7,zorder=-1)
        ax.plot(48314,56406,'D',mec='black',mew=1.6,mfc='#ffdf35',ms=10)
        ax.text(50500,56406,'56,406 true pairs\n48,314 different-fold hits',va='center',fontsize=11)
        ax.set(xlim=(0,96628),ylim=(0,60918),xlabel='Different-fold hits passed')
        ax.set_title(title+' and the other tools',fontsize=15,pad=13)
        ax.spines[['right','top']].set_visible(False)
        for axis in [ax.xaxis,ax.yaxis]:axis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    axes[0,0].set_ylabel('True pairs reached (same superfamily, 344 P-loop queries)',fontsize=12)
    handles=[Line2D([],[],marker='D',mfc='#ffdf35',mec='black',ls='',label='PROSITE PS00017')]
    handles += [Line2D([],[],color=c,ls=l,label=n,lw=2) for n,c,l in styles.values()]
    handles += [Line2D([],[],color=c,label='Kmerseek, '+n+' letters') for c,n in zip(colors,['2–3','4–8','9–19','20'])]
    handles.append(Line2D([],[],color='black',ls=':',label='Shuffled queries'))
    fig.legend(handles=handles,ncol=4,loc='upper center',frameon=False)
    fig.text(.095,.04,'Dots mark verified list ends. Dotted lines show 23 matched 0.6.0 controls.'
             + (' Historical 0.5.0 curves are sampled and omit controls.' if reference else ''))
    for ext in ('png','svg','pdf'):
        fig.savefig(folder/(('walker-comparison.' if reference else 'walker.')+ext),dpi=300)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--historical',type=Path)
    args=parser.parse_args()
    draw(args.out)
    if args.historical:
        draw(args.out,args.historical)
