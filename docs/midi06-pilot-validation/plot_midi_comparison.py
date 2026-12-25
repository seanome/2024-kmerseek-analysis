import csv,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import pubfig as pf
import matplotlib.pyplot as plt
pf.use_style()
rows=list(csv.DictReader(open(sys.argv[2])))
rows=[r for r in rows if r['dedup_transfers']=='True']
variants=['protein20_k5_lcFalse','dayhoff6_k9_lcFalse','hp_thomas_dill2_k19_lcFalse','hp_thomas_dill2_k30_lcFalse']
labels=['20 amino acids; k = 5','Dayhoff 6 groups; k = 9','Thomas–Dill H/P; k = 19','Thomas–Dill H/P; k = 30']
fig,axes=pf.figure(183,72,ncols=2,sharex=True,sharey=True)
for ax,sp,letter in zip(axes,['mouse','zebrafish'],'ab'):
 data={r['variant']:r for r in rows if r['species']==sp}
 assert set(data)==set(variants)
 for j,(field,label,color,marker,offset) in enumerate([('fmax_05','kmerseek 0.5',pf.OKABE_ITO['blue'],'o',.10),('fmax_06','kmerseek 0.6',pf.OKABE_ITO['vermillion'],'s',-.10)]):
  ax.plot([float(data[v][field]) for v in variants],[i+offset for i in range(4)],linestyle='none',marker=marker,color=color,label=label)
 ax.set_yticks(range(4),labels)
 ax.set_ylim(3.5,-.5);ax.set_xlim(0,1)
 ax.set_xlabel('Domain Fmax (higher is better)')
 ax.set_title('Human queries → '+sp)
 ax.grid(axis='y',color='#dddddd',linewidth=.3)
 pf.panel_label(ax,letter)
pf.shared_legend(fig)
# Checklist: shared 0–1 scale; versions have distinct colors and shapes; vertical
# offsets keep equal values visible; all eight species/settings are present;
# legend precedes marks; query/target and direction are labeled; no missing values.
pf.save(fig,sys.argv[3])
plt.close(fig)
